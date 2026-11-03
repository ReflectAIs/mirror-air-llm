
import argparse
import json
import logging
import os
import time
import gc
from tqdm import tqdm
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

import mlx.core as mx
import mlx.nn as nn
from sentencepiece import SentencePieceProcessor
from .persist import ModelPersister
import psutil
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, AutoModel, GenerationMixin, GenerationConfig
from .utils import clean_memory, load_layer, \
    find_or_create_local_splitted_path
from .adaptive_layer_manager import (
    AdaptiveLayerManager,
    AdaptiveLayerManagerConfig,
    WindowMode,
)
from .memory_providers import host_memory_provider, shard_size_provider
from .multi_layer_stream import MultiLayerStreamEngine



@dataclass
class ModelArgs:
    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    rope_theta: float
    rope_traditional: bool = True
    # Quantization: bits (4 or 8) enables quantized linear layers; None = FP16.
    quantize_bits: Optional[int] = None
    quantize_group_size: int = 64

def sanitize_config(config, weights=None):
    config.pop("model_type", None)
    n_heads = config["n_heads"] if 'n_heads' in config else config['num_attention_heads']
    if "n_kv_heads" not in config:
        config["n_kv_heads"] = n_heads
    if "head_dim" not in config:
        config["head_dim"] = config["dim"] // n_heads
    #if "hidden_dim" not in config:
    #    config["hidden_dim"] = weights["layers.0.feed_forward.w1.weight"].shape[0]
    #if config.get("vocab_size", -1) < 0:
    #    config["vocab_size"] = weights["output.weight"].shape[-1]
    if "rope_theta" not in config:
        config["rope_theta"] = 10000
    unused = ["multiple_of", "ffn_dim_multiplier"]
    for k in unused:
        config.pop(k, None)
    return config

def get_model_args_from_config(config):
    params = {}
    params["dim"] = config.hidden_size
    params["hidden_dim"] = config.intermediate_size
    params["n_heads"] = config.num_attention_heads
    if hasattr(config, "num_key_value_heads"):
        params["n_kv_heads"] = config.num_key_value_heads
    params["n_layers"] = config.num_hidden_layers
    params["vocab_size"] = config.vocab_size
    params["norm_eps"] = config.rms_norm_eps
    params["rope_traditional"] = False
    # FIX #368: respect rope_theta from the HF config instead of always
    # falling back to 10000 in sanitize_config(). Llama 3.x ships
    # rope_theta=500000; ignoring it corrupts all outputs.
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is not None:
        params["rope_theta"] = rope_theta

    sconfig = sanitize_config(params)

    # quantization = config.pop("quantization", None)
    model_args = ModelArgs(**sconfig)
    return model_args

class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def _norm(self, x):
        return x * mx.rsqrt(x.square().mean(-1, keepdims=True) + self.eps)

    def __call__(self, x):
        output = self._norm(x.astype(mx.float32)).astype(x.dtype)
        return self.weight * output


def _make_linear(args: ModelArgs, in_dims: int, out_dims: int, bias: bool = False):
    """Create a Linear or QuantizedLinear layer based on args.quantize_bits."""
    if args.quantize_bits is not None:
        return nn.QuantizedLinear(
            in_dims, out_dims, bias=bias,
            bits=args.quantize_bits, group_size=args.quantize_group_size,
        )
    return nn.Linear(in_dims, out_dims, bias=bias)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.n_heads: int = args.n_heads
        self.n_kv_heads: int = args.n_kv_heads

        self.repeats = self.n_heads // self.n_kv_heads

        self.scale = self.args.head_dim**-0.5

        self.wq = _make_linear(args, args.dim, args.n_heads * args.head_dim)
        self.wk = _make_linear(args, args.dim, args.n_kv_heads * args.head_dim)
        self.wv = _make_linear(args, args.dim, args.n_kv_heads * args.head_dim)
        self.wo = _make_linear(args, args.n_heads * args.head_dim, args.dim)
        self.rope = nn.RoPE(
            args.head_dim, traditional=args.rope_traditional, base=args.rope_theta
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.wq(x), self.wk(x), self.wv(x)

        # Prepare the queries, keys and values for the attention computation
        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        def repeat(a):
            a = mx.concatenate([mx.expand_dims(a, 2)] * self.repeats, axis=2)
            return a.reshape([B, self.n_heads, L, -1])

        keys, values = map(repeat, (keys, values))

        if cache is not None:
            key_cache, value_cache = cache
            queries = self.rope(queries, offset=key_cache.shape[2])
            keys = self.rope(keys, offset=key_cache.shape[2])
            keys = mx.concatenate([key_cache, keys], axis=2)
            values = mx.concatenate([value_cache, values], axis=2)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        scores = (queries * self.scale) @ keys.transpose(0, 1, 3, 2)
        if mask is not None:
            scores += mask
        scores = mx.softmax(scores.astype(mx.float32), axis=-1).astype(scores.dtype)
        output = (scores @ values).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.wo(output), (keys, values)


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.w1 = _make_linear(args, args.dim, args.hidden_dim)
        self.w2 = _make_linear(args, args.hidden_dim, args.dim)
        self.w3 = _make_linear(args, args.dim, args.hidden_dim)

    def __call__(self, x) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args=args)
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.args = args

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        r, cache = self.attention(self.attention_norm(x), mask, cache)
        h = x + r
        r = self.feed_forward(self.ffn_norm(h))
        out = h + r
        return out, cache

def sample(logits, temperature=0):
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    else:
        return mx.random.categorical(logits * (1 / temperature))


def _coerce_to_mlx_array(x):
    """Convert common tokenizer outputs to an MLX array for embedding lookup."""
    if isinstance(x, mx.array):
        return x

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()

    return mx.array(x)


class AirLLMLlamaMlx:

    # customize layer names here
    def set_layer_names_dict(self):
        self.layer_names_dict = {'embed': 'model.embed_tokens',
                       'layer_prefix': 'model.layers',
                       'norm': 'model.norm',
                       'lm_head': 'lm_head',}


    def record_memory(self, msg=None):
        if not self.show_memory_util:
            return

        available = psutil.virtual_memory().available / 1024 / 1024
        if self.least_available is None:
            self.least_available = available
        else:
            self.least_available = min(available, self.least_available)

        consumed = self.initial_available - available
        max_consumed = self.initial_available - self.least_available

        print(f"[{msg}] - available mem: {available:.02f}mb, consumed: {consumed:.02f}mb, least available:{available:.02f}mb, max consumed: {max_consumed:.02f}mb")

    def __init__(self, model_local_path_or_repo_id, device="cuda:0", dtype=None, max_seq_len=512,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=True, test_nonlayered=False, show_memory_util=False,
                 delete_original=False, adaptive_streaming=False, window_size=2,
                 max_resident_layers=3, memory_safety_reserve_gb=4, prefetch_distance=1,
                 auto_window=False, quantize_bits=None, quantize_group_size=64):

        self.hf_token = hf_token
        self.set_layer_names_dict()
        self.test_nonlayered = test_nonlayered
        self.show_memory_util = show_memory_util
        self.least_available = None
        self.initial_available = psutil.virtual_memory().available / 1024 / 1024

        # --- Adaptive multi-layer streaming configuration (Apple Silicon) ---
        self.adaptive_streaming = adaptive_streaming
        self.adaptive_manager = None
        self.adaptive_engine = None
        if adaptive_streaming:
            mode = WindowMode.AUTO if auto_window else WindowMode.FIXED
            cfg = AdaptiveLayerManagerConfig(
                mode=mode,
                window_size=window_size,
                max_resident_layers=max_resident_layers,
                memory_safety_reserve_bytes=int(memory_safety_reserve_gb * 1024 ** 3),
                prefetch_distance=prefetch_distance,
            )
            self.adaptive_manager = AdaptiveLayerManager(
                config=cfg,
                memory_provider=host_memory_provider,
                # Estimate per-layer sizes from the on-disk shards so the
                # manager can track resident memory accurately (used by the
                # auto-window-sizing logic).
                layer_size_provider=shard_size_provider(
                    str(find_or_create_local_splitted_path(model_local_path_or_repo_id)[1])
                ),
            )



        self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(model_local_path_or_repo_id,
                                                                                         layer_shards_saving_path,
                                                                                         compression=compression,
                                                                                         layer_names=self.layer_names_dict,
                                                                                         hf_token=hf_token,
                                                                                         delete_original=delete_original)
        if hf_token is not None:
            self.config = AutoConfig.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            self.config = AutoConfig.from_pretrained(self.model_local_path, trust_remote_code=True)


        self.model_args = get_model_args_from_config(self.config)
        # Apply quantization settings (None = FP16, 4/8 = quantized).
        self.model_args.quantize_bits = quantize_bits
        self.model_args.quantize_group_size = quantize_group_size
        # When True, weights are loaded from a persistent quantized checkpoint
        # (already quantized) rather than quantized on the fly.
        self._use_persistent_quantized = quantize_bits is not None

        self.layer_names = [self.layer_names_dict['embed']] + \
                           [f'{self.layer_names_dict["layer_prefix"]}.{i}' for i in range(self.model_args.n_layers)] + \
                           [self.layer_names_dict['norm'], self.layer_names_dict['lm_head']]

        # Register the transformer layer names (indices 1..n_layers) with the
        # adaptive manager so it can track residency for the sliding window.
        if self.adaptive_manager is not None:
            self.adaptive_manager.register_layers(self.layer_names)

        self.tokenizer = self.get_tokenizer(hf_token=hf_token)


    def get_tokenizer(self, hf_token=None):
        if hf_token is not None:
            return AutoTokenizer.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            return AutoTokenizer.from_pretrained(self.model_local_path, trust_remote_code=True)


    def generate(self, x, temperature=0, max_new_tokens=None, **kwargs):
        x = _coerce_to_mlx_array(x)
        tokens = []
        for token in self.model_generate(x, temperature=temperature):
            tokens.append(token)


            if len(tokens) >= max_new_tokens:
                break


        s = self.tokenizer.decode([t.item() for t in tokens])
        return s

    def _load_tied_lm_head_state(self):
        """Load the lm_head weights, falling back to tied embeddings.

        Some models (e.g. SmolLM) share the lm_head weights with the embedding
        layer and do not persist a separate lm_head shard. In that case we reuse
        the embedding weights so the MLX path works with tied-embedding
        checkpoints.
        """
        embed_state = ModelPersister.get_model_persister().load_model(
            self.layer_names_dict['embed'], self.checkpoint_path
        )
        # The persister returns the embedding under 'tok_embeddings';
        # nn.Linear.update() expects a 'weight' key.
        return {'weight': embed_state['tok_embeddings']['weight']}

    def _quantize_state(self, state):
        """Quantize a layer's weight dict for QuantizedLinear layers.

        ``state`` is a nested dict (e.g. {'attention': {'wq': {'weight': ...}},
        'feed_forward': {...}, 'attention_norm': {'weight': ...}}). When
        quantize_bits is set, each leaf weight tensor is quantized via
        mx.quantize into [w, scales, biases] and reformatted so that
        QuantizedLinear.update() can consume it.
        """
        if self.model_args.quantize_bits is None:
            return state
        bits = self.model_args.quantize_bits
        group_size = self.model_args.quantize_group_size

        def _quantize_node(node):
            if isinstance(node, dict):
                # A Linear layer is a dict with a 2D 'weight' tensor. Quantize
                # it as a unit into {'weight','scales','biases'} for
                # QuantizedLinear.update(). Other dicts (nested modules) recurse.
                if "weight" in node and getattr(node["weight"], "ndim", 0) >= 2:
                    w = node["weight"]
                    q = mx.quantize(w, bits=bits, group_size=group_size)
                    return {
                        "weight": q[0],
                        "scales": q[1],
                        "biases": q[2],
                    }
                return {k: _quantize_node(v) for k, v in node.items()}
            # Non-dict leaf tensors (e.g. 1D norm weights) are left as-is.
            return node

        return _quantize_node(state)

    def _build_adaptive_engine(self):
        """Build a MultiLayerStreamEngine for the transformer layer loop.

        The engine loads each transformer layer (indices 1..n_layers in
        ``self.layer_names``) via the MLX persister, moves it onto the device,
        executes it, and releases it when it slides out of the window.
        """
        layer_indices = list(range(1, self.model_args.n_layers + 1))

        def load_layer(idx):
            if self.model_args.quantize_bits is not None:
                # Load from the persistent quantized checkpoint (e.g. .8bit).
                from .quantize_checkpoint import load_quantized_layer
                qpath = f"{self.checkpoint_path}.{self.model_args.quantize_bits}bit"
                state = load_quantized_layer(
                    os.path.join(qpath, f'{self.layer_names_dict["layer_prefix"]}.{idx - 1}.mlx.npz')
                )
                # load_quantized_layer applies the torch->MLX renames and
                # reconstructs the nested structure for QuantizedLinear.update().
                return state
            return ModelPersister.get_model_persister().load_model(
                f'{self.layer_names_dict["layer_prefix"]}.{idx - 1}',
                self.checkpoint_path,
            )['layers'][idx - 1]

        def move_to_device(idx, state):
            # MLX arrays are lazy; the persister already returns device-ready
            # arrays. Nothing extra to do here.
            return state

        def execute(idx):
            l = TransformerBlock(args=self.model_args)
            # Reuse the weights already loaded by the prefetch queue instead of
            # reloading them from disk (avoids a redundant double-load).
            state = None
            if self.adaptive_engine is not None:
                state = self.adaptive_engine.get_resident_state(idx)
            if state is None:
                state = load_layer(idx)
            # If loading from a persistent quantized checkpoint, the weights are
            # already quantized (dicts of weight/scales/biases) — do NOT
            # re-quantize. Otherwise quantize on the fly.
            if not self._use_persistent_quantized:
                state = self._quantize_state(state)
            l.update(state)
            slot = idx - 1
            # Pass the existing KV cache for this layer (None during prompt
            # processing, the cached KV during generation).
            prev_cache = None
            if slot < len(self._adaptive_cache):
                prev_cache = self._adaptive_cache[slot]
            out, c = l(self._adaptive_x, mask=self._adaptive_mask, cache=prev_cache)
            mx.eval(out)
            # Chain the output into the next layer's input.
            self._adaptive_x = out
            # The cache list is grown during prompt processing (append) and
            # overwritten during generation (index assignment).
            while len(self._adaptive_cache) <= slot:
                self._adaptive_cache.append(None)
            self._adaptive_cache[slot] = c
            return out

        def release(idx):
            # MLX layers are ephemeral; nothing persistent to release.
            return None

        engine = MultiLayerStreamEngine(
            layer_names=[self.layer_names[i] for i in layer_indices],
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=self.adaptive_manager,
        )
        # MLX loading creates lazy arrays tied to the calling thread. A
        # background prefetch worker's arrays cannot be evaluated in the main
        # thread (raises "There is no Stream(...) in current thread"), so
        # disable the background prefetch worker and load synchronously.
        engine.prefetch_enabled = False
        return engine

    def model_generate(self, x, temperature=0, max_new_tokens=None):
        cache = []
        TEST_NO_LAYERED = True

        # Make an additive causal mask. We will need that to process the prompt.
        mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])

        # --- Adaptive multi-layer streaming path (Apple Silicon) ---
        # When enabled, the transformer layer loop is driven by the
        # MultiLayerStreamEngine, which keeps a sliding window of resident
        # layers and prefetches the next layer asynchronously. The original
        # synchronous single-layer path below remains the default fallback.
        if self.adaptive_streaming:
            self._adaptive_cache = cache
            self._adaptive_x = None
            self.adaptive_engine = self._build_adaptive_engine()

        # First we process the prompt x the same was as in __call__ but
        # save the caches in cache

        self.record_memory('before_tok_embeddings')
        self.tok_embeddings = nn.Embedding(self.model_args.vocab_size, self.model_args.dim)
        #w0 = self.tok_embeddings.weight[0][0]
        mask = mask.astype(self.tok_embeddings.weight.dtype)

        # Capture the dtype-cast mask for the adaptive engine (the mask must
        # match the embedding weight dtype used in the layer loop).
        if self.adaptive_streaming:
            self._adaptive_mask = mask

        self.record_memory('before_loading_tok')
        update_weights = ModelPersister.get_model_persister().load_model(self.layer_names_dict['embed'], self.checkpoint_path)

        self.record_memory('after_loading_tok')
        self.tok_embeddings.update(update_weights['tok_embeddings'])
        #w1 = self.tok_embeddings.weight[0][0]

        #assert w0 != w1, f"weight should change after updates, weights: {update_weights}"

        x = self.tok_embeddings(x)
        # force execution
        mx.eval(x)

        if not self.test_nonlayered:

            del self.tok_embeddings
            gc.collect()
        else:
            print(f"self.test_nonlayered:{self.test_nonlayered}, save layers")
            self.layers = []

        self.record_memory('after_tok_embeddings')
        #for l in self.layers:

        if self.adaptive_streaming:
            # Adaptive path: drive the layer loop through the sliding-window
            # engine, which prefetches the next layer while the current one
            # executes. The engine writes each layer's cache into
            # self._adaptive_cache (== cache) and returns the final x.
            self._adaptive_x = x
            x = self.adaptive_engine.run(start_idx=1, end_idx=self.model_args.n_layers + 1)
            self._adaptive_x = None
        else:
            for il in tqdm(range(self.model_args.n_layers), desc='running layers'):
                self.record_memory(f'before layer {il}')
                l = TransformerBlock(args=self.model_args)
                l.update(
                    ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{il}',
                                                                     self.checkpoint_path)['layers'][il]
                )

                x, c = l(x, mask=mask)
                # force execution
                mx.eval(x)
                # We store the per layer cache in a simple python list
                cache.append(c)

                if not self.test_nonlayered:
                    del l
                    gc.collect()
                else:
                    self.layers.append(l)
                self.record_memory(f'after layer {il}')

        self.record_memory('before_norm')
        self.norm = RMSNorm(self.model_args.dim, eps=self.model_args.norm_eps)
        self.norm.update(
            ModelPersister.get_model_persister().load_model(self.layer_names_dict['norm'], self.checkpoint_path)['norm']
        )
        x = self.norm(x)
        # force execution
        mx.eval(x)
        if not self.test_nonlayered:
            del self.norm
            gc.collect()
        self.record_memory('after_norm')

        # We only care about the last logits that generate the next token
        self.record_memory('before_lmhead')
        self.output = nn.Linear(self.model_args.dim, self.model_args.vocab_size, bias=False)
        # Some models (e.g. SmolLM) use tied embeddings: there is no separate
        # lm_head shard. Fall back to the embedding shard in that case so the
        # MLX path works with tied-embedding checkpoints too.
        lm_head_state = None
        try:
            lm_head_state = ModelPersister.get_model_persister().load_model(
                self.layer_names_dict['lm_head'], self.checkpoint_path
            )['output']
        except Exception:  # noqa: BLE001 - tied-embedding fallback
            logger.warning(
                "lm_head shard not found; falling back to tied embeddings",
                exc_info=True,
            )
            lm_head_state = self._load_tied_lm_head_state()
        self.output.update(lm_head_state)
        y = self.output(x[:, -1])
        # force execution
        mx.eval(y)

        if not self.test_nonlayered:
            del self.output
            gc.collect()
        self.record_memory('after_lmhead')
        y = sample(y)


        # y now has size [1]
        # Since MLX is lazily evaluated nothing is computed yet.
        # Calling y.item() would force the computation to happen at
        # this point but we can also choose not to do that and let the
        # user choose when to start the computation.
        yield y



        # Now we parsed the prompt and generated the first token we
        # need to feed it back into the model and loop to generate the
        # rest.
        while True:
            # Unsqueezing the last dimension to add a sequence length
            # dimension of 1
            x = y[:, None]

            if not self.test_nonlayered:
                self.record_memory('before_tok_embeddings')
                self.tok_embeddings = nn.Embedding(self.model_args.vocab_size, self.model_args.dim)
                #w0 = self.tok_embeddings.weight[0][0]
                self.tok_embeddings.update(
                    ModelPersister.get_model_persister().load_model(self.layer_names_dict['embed'], self.checkpoint_path)['tok_embeddings'])
                #w1 = self.tok_embeddings.weight[0][0]

                #assert w0 != w1, f"weight should change after updates."
            x = self.tok_embeddings(x)

            # force execution
            mx.eval(x)
            if not self.test_nonlayered:
                del self.tok_embeddings
                gc.collect()
            self.record_memory('after_tok_embeddings')

            if self.adaptive_streaming:
                # Adaptive path: reuse the sliding-window engine for the
                # generation step. The engine's execute callback reads
                # self._adaptive_x and writes each layer's cache into
                # self._adaptive_cache (== cache). During generation there is
                # no causal mask (single new token with cached KV).
                self._adaptive_x = x
                self._adaptive_mask = None
                x = self.adaptive_engine.run(start_idx=1, end_idx=self.model_args.n_layers + 1)
                self._adaptive_x = None
            else:
                for i in tqdm(range(len(cache)), desc='running layers'):
                    self.record_memory(f'before layer {il}')
                    # We are overwriting the arrays in the cache list. When
                    # the computation will happen, MLX will be discarding the
                    # old cache the moment it is not needed anymore.

                    if not self.test_nonlayered:
                        l = TransformerBlock(args=self.model_args)
                        l.update(ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{i}',
                                                                                 self.checkpoint_path)['layers'][i])
                    else:
                        l = self.layers[i]

                    x, cache[i] = l(x, mask=None, cache=cache[i])
                    # force execution
                    mx.eval(x)
                    if not self.test_nonlayered:
                        del l
                        gc.collect()
                    self.record_memory(f'after layer {il}')

            self.record_memory('before_norm')
            if not self.test_nonlayered:
                self.norm = RMSNorm(self.model_args.dim, eps=self.model_args.norm_eps)
                self.norm.update(ModelPersister.get_model_persister().load_model(self.layer_names_dict['norm'], self.checkpoint_path)['norm'])
            x = self.norm(x)
            # force execution
            mx.eval(x)

            if not self.test_nonlayered:
                del self.norm
                gc.collect()

            self.record_memory('after_norm')

            if not self.test_nonlayered:
                self.output = nn.Linear(self.model_args.dim, self.model_args.vocab_size, bias=False)
                try:
                    lm_head_state = ModelPersister.get_model_persister().load_model(
                        self.layer_names_dict['lm_head'], self.checkpoint_path
                    )['output']
                except Exception:  # noqa: BLE001 - tied-embedding fallback
                    lm_head_state = self._load_tied_lm_head_state()
                self.output.update(lm_head_state)
            y = sample(self.output(x[:, -1]))

            # force execution
            mx.eval(y)
            if not self.test_nonlayered:
                del self.output
                gc.collect()

            self.record_memory('after_lmhead')
            yield y
