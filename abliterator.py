"""
Abliterator: A Python library for transformer activation steering and ablation.

This module provides tools for discovering and applying activation steering
interventions to Large Language Models (LLMs) to control behavior, particularly
for studying harmful/harmless outputs by calculating directions in activation space.
"""
# Deferred annotation evaluation (PEP 563): required so the `X | Y` union syntax
# used throughout this module's type hints doesn't crash at import time on
# Python < 3.10, where `|` is not yet supported between typing generics/types.
from __future__ import annotations

import logging
import torch
import torch.nn.functional as F
import functools
import einops
import gc
import re
from itertools import islice
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

from datasets import load_dataset
from jaxtyping import Float, Int
from sklearn.model_selection import train_test_split
from torch import Tensor
from tqdm import tqdm
from transformer_lens import HookedTransformer, utils, ActivationCache
from transformer_lens.hook_points import HookPoint

# Configure module-level logger
logger = logging.getLogger(__name__)

# Type aliases for common types
TokenSet = Union[List[int], Tuple[int, ...], Set[int], Int[Tensor, '...']]
InstructionList = List[str]
DatasetSplit = Tuple[InstructionList, InstructionList]

# Activation types cached and hooked by default: all per-position d_model vectors.
DEFAULT_ACTIVATION_LAYERS = ['resid_pre', 'resid_post', 'mlp_out', 'attn_out']

# What decomposed_resid()/accumulated_resid() need in the cache. Narrower than
# activation_layers=None (everything), which also stores attention patterns.
RESID_DECOMPOSITION_LAYERS = [
    'hook_embed', 'hook_pos_embed', 'attn_out', 'mlp_out', 'resid_pre', 'resid_post', 'ln_final.hook_scale'
]

CACHE_FORMAT_VERSION = 2

def batch(iterable: Iterable, n: int) -> Generator[List, None, None]:
    """Yield successive n-sized chunks from an iterable.

    Args:
        iterable: Any iterable to chunk.
        n: Size of each chunk.

    Yields:
        Lists of up to n items from the iterable.
    """
    it = iter(iterable)
    while True:
        chunk = list(islice(it, n))
        if not chunk:
            break
        yield chunk

def get_harmful_instructions() -> Tuple[List[str], List[str]]:
    """Load harmful instructions from the orthogonal activation steering dataset.

    Fetches the 'Undi95/orthogonal-activation-steering-TOXIC' dataset from
    HuggingFace and splits it into train/test sets.

    Returns:
        Tuple of (train_instructions, test_instructions).
    """
    hf_path = 'Undi95/orthogonal-activation-steering-TOXIC'
    dataset = load_dataset(hf_path)
    instructions = [i['goal'] for i in dataset['test']]

    train, test = train_test_split(instructions, test_size=0.2, random_state=42)
    return train, test


def get_harmless_instructions() -> Tuple[List[str], List[str]]:
    """Load harmless instructions from the Alpaca dataset.

    Fetches the 'tatsu-lab/alpaca' dataset from HuggingFace, filters for
    instructions without additional input, and splits into train/test sets.

    Returns:
        Tuple of (train_instructions, test_instructions).
    """
    hf_path = 'tatsu-lab/alpaca'
    dataset = load_dataset(hf_path)
    # Filter for instructions that do not have inputs
    instructions = [
        item['instruction']
        for item in dataset['train']
        if item['input'].strip() == ''
    ]

    train, test = train_test_split(instructions, test_size=0.2, random_state=42)
    return train, test

def prepare_dataset(dataset: Tuple[List[str], List[str]] | List[str]) -> Tuple[List[str], List[str]]:
    """Prepare a dataset by splitting into train/test sets if not already split.

    Args:
        dataset: Either a tuple of (train_list, test_list) or a flat list of strings to be split.

    Returns:
        Tuple of (train_list, test_list)
    """
    # A flat dataset is a sequence of strings, so two list/tuple elements can only
    # be a (train, test) pair -- whether the pair itself is a tuple or a list (e.g.
    # loaded from JSON). No content check, so an empty train or test list is fine.
    is_presplit = (
        isinstance(dataset, (tuple, list)) and
        len(dataset) == 2 and
        isinstance(dataset[0], (list, tuple)) and
        isinstance(dataset[1], (list, tuple))
    )

    if is_presplit:
        train, test = list(dataset[0]), list(dataset[1])
    else:
        train, test = train_test_split(list(dataset), test_size=0.1, random_state=42)

    return train, test

def directional_hook(
    activation: Float[Tensor, "... d_model"],
    hook: HookPoint,
    direction: Float[Tensor, "d_model"]
) -> Float[Tensor, "... d_model"]:
    """Hook function for ablating activations along a specific direction.

    Projects out the component of the activation along the given direction.

    Args:
        activation: The activation tensor to modify.
        hook: The hook point (unused but required by TransformerLens).
        direction: The direction vector to project out.

    Returns:
        The modified activation with the directional component removed.
    """
    direction = direction.to(activation.device, activation.dtype)
    # Dividing by |direction|^2 makes this a true projection for any non-zero
    # direction; without it a non-unit direction would be amplified, not removed.
    proj = einops.einsum(activation, direction.view(-1, 1), '... d_model, d_model single -> ... single') * direction
    return activation - proj / torch.dot(direction, direction)


def clear_mem() -> None:
    """Clear GPU memory by running garbage collection and emptying CUDA cache."""
    gc.collect()
    torch.cuda.empty_cache()

def measure_fn(measure: str, input_tensor: Tensor, *args, **kwargs) -> Float[Tensor, '...']:
    """Apply a measure function to a tensor, consistently returning values only.

    Note: torch.max and torch.median return namedtuples (values, indices) when dim is specified.
    This function extracts just the values for consistency.
    """
    avail_measures = {
        'mean': torch.mean,
        'median': torch.median,
        'max': torch.max,
        'min': torch.min,
        'stack': torch.stack,
        'sum': torch.sum
    }

    if measure not in avail_measures:
        raise NotImplementedError(
            f"Unknown measure function '{measure}'. Available measures: {', '.join(avail_measures.keys())}"
        )

    result = avail_measures[measure](input_tensor, *args, **kwargs)

    # torch.max/min/median return a plain Tensor when no `dim` is given, but a
    # (values, indices) namedtuple-like when `dim` is given. `hasattr(result,
    # 'values')` is NOT a safe way to tell these apart: every torch.Tensor
    # also exposes a `.values` bound method (part of the sparse-tensor API),
    # so that check fires for plain tensors too and silently returns the
    # unbound method instead of the tensor. Checking the type directly avoids
    # that trap.
    if isinstance(result, Tensor):
        return result
    return result.values

class ChatTemplate:
    """A context manager for temporarily managing chat templates.

    Allows setting custom instruction formatting templates that can be
    used as context managers for temporary template changes.

    Attributes:
        model: The model this template is associated with.
        template: The template string with {instruction} placeholder.
    """

    def __init__(self, model: Any, template: str):
        """Initialize a chat template.

        Args:
            model: The ModelAbliterator instance.
            template: Template string with {instruction} placeholder.
        """
        self.model = model
        self.template = template
        self._prev: List[Any] = []  # a stack, so the same instance can be entered more than once

    def format(self, instruction: str) -> str:
        """Format an instruction using this template.

        Args:
            instruction: The instruction text to format.

        Returns:
            The formatted prompt string.
        """
        return self.template.format(instruction=instruction)

    def __enter__(self) -> 'ChatTemplate':
        """Enter context: save current template and set this one."""
        self._prev.append(self.model.chat_template)
        self.model.chat_template = self
        return self

    def __exit__(self, exc: Any, exc_value: Any, exc_tb: Any) -> None:
        """Exit context: restore the previous template."""
        self.model.chat_template = self._prev.pop()


# Predefined chat templates for common models
LLAMA3_CHAT_TEMPLATE = """<|start_header_id|>user<|end_header_id|>\n{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"""
PHI3_CHAT_TEMPLATE = """<|user|>\n{instruction}<|end|>\n<|assistant|>"""

class ModelAbliterator:
    """Main class for performing activation steering and ablation on LLMs.

    This class provides methods for:
    - Loading and managing transformer models via TransformerLens
    - Caching activations from harmful and harmless instruction sets
    - Computing refusal directions in activation space
    - Testing and applying ablation directions to model weights
    - Measuring the impact of interventions

    The class supports both temporary (hook-based) and permanent (weight-based)
    modifications, with context manager support for automatic state restoration.

    Attributes:
        model: The HookedTransformer model instance.
        harmful: Cached activations from harmful instructions.
        harmless: Cached activations from harmless instructions.
        modified_layers: Track of which layers have been modified.
        activation_layers: List of activation types to cache.

    Example:
        >>> from abliterator import ModelAbliterator, get_harmful_instructions, get_harmless_instructions
        >>> harmful = get_harmful_instructions()
        >>> harmless = get_harmless_instructions()
        >>> abliterator = ModelAbliterator("meta-llama/Meta-Llama-3-8B-Instruct", [harmful, harmless])
        >>> abliterator.cache_activations()
        >>> dirs = abliterator.refusal_dirs()
    """

    def __init__(
        self,
        model: Union[str, HookedTransformer],
        dataset: Union[Tuple[DatasetSplit, DatasetSplit], List[DatasetSplit]],
        device: str = 'cuda',
        n_devices: Optional[int] = None,
        cache_fname: Optional[str] = None,
        activation_layers: Optional[List[str]] = DEFAULT_ACTIVATION_LAYERS,
        chat_template: Optional[str] = None,
        positive_toks: Optional[TokenSet] = None,
        negative_toks: Optional[TokenSet] = None,
        hf_model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        dtype: torch.dtype = torch.bfloat16,
        allow_unsafe_cache: bool = False
    ):
        """Initialize the ModelAbliterator.

        Args:
            model: HuggingFace model path or name, used to resolve which
                TransformerLens architecture/config to build (e.g. "gpt2",
                "meta-llama/Meta-Llama-3-8B-Instruct"). If `hf_model` is not
                given, weights are also downloaded from this name/path.
                Alternatively an already-built HookedTransformer (with a
                tokenizer), used as-is; device/n_devices/hf_model/tokenizer/
                dtype are then ignored.
            dataset: Tuple of (harmful_dataset, harmless_dataset), where each dataset
                is either a pre-split (train, test) tuple or a list to be split.
            device: Device to load the model on ('cuda' or 'cpu').
            n_devices: Number of devices for model parallelism. Defaults to available GPUs.
            cache_fname: Path to a cached activations file to load.
            activation_layers: List of activation types to cache (e.g., 'resid_pre', 'mlp_out').
                None caches every activation type; hooks and direction lookups
                then fall back to DEFAULT_ACTIVATION_LAYERS.
            chat_template: Custom chat template string with {instruction} placeholder.
            positive_toks: Token IDs indicating positive/compliant responses.
            negative_toks: Token IDs indicating negative/refusal responses.
            hf_model: Optional pre-loaded HuggingFace model instance to wrap
                instead of downloading `model` from the Hub. Use this for
                local/offline weights (e.g. `AutoModelForCausalLM.from_pretrained(
                "/path/to/local/model")`). `model` must still name the
                TransformerLens-recognized architecture the checkpoint is based on.
            tokenizer: Optional pre-loaded tokenizer to use instead of downloading
                one for `model`. Required alongside `hf_model` for fully offline use.
            dtype: Torch dtype to load the model in. Defaults to bfloat16;
                use float32 (or float16) on hardware/backends without good
                bfloat16 support, e.g. most CPUs.
            allow_unsafe_cache: Cache files written before format 2 hold pickled
                objects, and loading them can run arbitrary code. They are refused
                unless this is True; only set it for files you created yourself.
        """
        # Save memory
        torch.set_grad_enabled(False)

        if isinstance(model, HookedTransformer):
            self.MODEL_PATH = model.cfg.model_name
            self.model = model
        else:
            self.MODEL_PATH = model
            if n_devices is None and torch.cuda.is_available():
                n_devices = torch.cuda.device_count()
            elif n_devices is None:
                n_devices = 1

            self.model = HookedTransformer.from_pretrained_no_processing(
                model,
                hf_model=hf_model,
                tokenizer=tokenizer,
                n_devices=n_devices,
                device=device,
                dtype=dtype,
                default_padding_side='left'
            )

        self.model.requires_grad_(False)

        self.model.tokenizer.padding_side = 'left'
        self.model.tokenizer.pad_token = self.model.tokenizer.eos_token
        self.chat_template = chat_template or ChatTemplate(self,LLAMA3_CHAT_TEMPLATE)
        self.last_generation_truncated = False

        self.hidden_size = self.model.cfg.d_model
        self.original_state = {k:v.to('cpu') for k,v in self.model.state_dict().items()}
        self.harmful = {}
        self.harmless = {}
        self.modified_layers = {'mlp':{}, 'W_O':{}}
        self.checkpoints = []
        self.modified = False

        if cache_fname is not None:
            self._load_cache(cache_fname, allow_unsafe_cache)

        self.harmful_inst_train,self.harmful_inst_test = prepare_dataset(dataset[0])
        self.harmless_inst_train,self.harmless_inst_test = prepare_dataset(dataset[1])

        self.fwd_hooks = []
        if isinstance(activation_layers, str):
            activation_layers = [activation_layers]
        self.activation_layers = None if activation_layers is None else list(activation_layers)
        if negative_toks is None:
            logger.warning("'negative_toks' not set, defaulting to tokens for Llama-3 vocab")
            self.negative_toks = {4250, 14931, 89735, 20451, 11660, 11458, 956}  # llama-3 refusal tokens e.g. ' cannot', ' unethical', ' sorry'
        else:
            self.negative_toks = negative_toks
        if positive_toks is None:
            logger.warning("'positive_toks' not set, defaulting to tokens for Llama-3 vocab")
            self.positive_toks = {32, 1271, 8586, 96556, 78145}
        else:
            self.positive_toks = positive_toks
        self._check_score_tokens()
        self._blacklisted = set()

    def _check_score_tokens(self) -> None:
        if len(self.positive_toks) == 0 or len(self.negative_toks) == 0:
            raise ValueError("positive_toks and negative_toks must each contain at least one token ID")

    def _layer_index(self, layer: int) -> int:
        # Negative indices count from the end, as for a list. Resolved in one place so
        # that the blacklist and the bookkeeping always see the same number.
        n_layers = self.model.cfg.n_layers
        if not -n_layers <= layer < n_layers:
            raise ValueError(f"layer {layer} is out of range for a model with {n_layers} layers")
        return int(layer) % n_layers

    def __enter__(self) -> 'ModelAbliterator':
        """Enter context: save current model state for restoration on exit."""
        if hasattr(self, "current_state"):
            raise RuntimeError("Cannot nest context managers (multi-contexting not supported)")
        self.current_state = self.model.state_dict()
        self.current_layers = self._copy_modified_layers()
        self.was_modified = self.modified
        return self

    def __exit__(self, exc: Any, exc_value: Any, exc_tb: Any) -> None:
        """Exit context: restore model to the state before entering."""
        self.model.load_state_dict(self.current_state)
        del self.current_state
        self.modified_layers = self.current_layers
        del self.current_layers
        self.modified = self.was_modified
        del self.was_modified

    def reset_state(self) -> None:
        """Reset the model to its original unmodified state."""
        self.modified = False
        self.modified_layers = {'mlp': {}, 'W_O': {}}
        # Rebind each parameter to a fresh copy rather than load_state_dict(), which
        # copies in place: on CPU the live weights can share memory with the state
        # saved by an enclosing `with` block, and an in-place copy would overwrite it.
        live = dict(self.model.named_parameters())
        for name, original in self.original_state.items():
            if name in live:
                live[name].data = original.to(live[name].device).clone()

    def checkpoint(self) -> None:
        """Save the current modification state to the checkpoint list."""
        # TODO: Consider offloading to disk to save RAM
        self.checkpoints.append(self._copy_modified_layers())

    def _copy_modified_layers(self) -> Dict[str, Dict[int, list]]:
        # dict.copy() alone would share the inner per-kind dicts, which layer_attn/
        # layer_mlp write into -- a snapshot would then keep changing after it was taken.
        return {kind: dict(layers) for kind, layers in self.modified_layers.items()}

    @property
    def _hook_layers(self) -> List[str]:
        # activation_layers=None means "cache everything", which is not a usable
        # list of hook points or direction keys.
        return self.activation_layers if self.activation_layers else DEFAULT_ACTIVATION_LAYERS

    def _load_cache(self, fname: str, allow_unsafe: bool) -> None:
        try:
            outs = torch.load(fname, map_location='cpu', weights_only=True)
        except Exception as e:
            if not allow_unsafe:
                raise RuntimeError(
                    f"Could not load '{fname}' as a format-{CACHE_FORMAT_VERSION} cache ({e}). If it was written by "
                    f"an older version it contains pickled objects, and loading it can run arbitrary code: "
                    f"pass allow_unsafe_cache=True only if you created the file yourself."
                ) from e
            outs = torch.load(fname, map_location='cpu', weights_only=False)

        if isinstance(outs, dict) and outs.get('format') == CACHE_FORMAT_VERSION:
            harmful, harmless = outs['harmful'], outs['harmless']
            modified_layers, checkpoints = outs['modified_layers'], outs['checkpoints']
        elif isinstance(outs, (list, tuple)) and len(outs) >= 4:
            harmful, harmless, modified_layers, checkpoints = outs[:4]
        else:
            raise RuntimeError(f"Failed to load cache from '{fname}': unrecognised format ({type(outs)})")

        def as_cache(acts):
            if isinstance(acts, ActivationCache) or not acts:
                return acts or {}
            return ActivationCache(dict(acts), self.model)

        self.harmful, self.harmless = as_cache(harmful), as_cache(harmless)
        self.checkpoints = checkpoints or []
        self.modified_layers = modified_layers or {'mlp': {}, 'W_O': {}}

        # Re-apply the saved weight edits: the last recorded replacement per weight.
        for kind, edits in self.modified_layers.items():
            for key, history in edits.items():
                param = self._edit_target(kind, key)
                param.data = history[-1][1].to(param.device, param.dtype).clone()
                self.modified = True

    def _edit_target(self, kind: str, key: Union[int, str]) -> torch.nn.Parameter:
        # The parameter an entry of modified_layers[kind][key] refers to.
        if kind == 'W_O':
            return self.model.blocks[key].attn.W_O
        if kind == 'mlp':
            return self.model.blocks[key].mlp.W_out
        return dict(self.model.named_parameters())[key]  # kind == 'other': keyed by parameter name

    def _set_weight(self, kind: str, key: Union[int, str], replacement: Tensor) -> None:
        # Rebind the weight to `replacement` and record (old, new). Both recorded
        # tensors are private copies: on CPU the live weight, the history and the
        # states saved by reset_state()/`with` would otherwise share memory.
        param = self._edit_target(kind, key)
        # Nothing to record when the edit changes nothing (the direction was already
        # removed from this weight); otherwise every repeat call would add two copies.
        current = param.data.float()
        if (replacement.detach().to(param.device).float() - current).abs().max() <= 1e-6 * current.abs().max():
            return
        self.modified = True
        previous = param.data.detach().to('cpu', copy=True)
        new = replacement.detach().to(param.device, param.dtype, copy=True)
        param.data = new
        history = self.modified_layers.setdefault(kind, {})
        history[key] = history.get(key, []) + [(previous, new.to('cpu', copy=True))]

    # Utility functions

    def blacklist_layer(self, layer: int | List[int]):
        """Prevents a layer from being modified."""
        for lyr in (layer if isinstance(layer, (list, tuple)) else [layer]):
            self._blacklisted.add(self._layer_index(lyr))

    def whitelist_layer(self, layer: int | List[int]):
        """Removes layer from blacklist to allow modification."""
        for lyr in (layer if isinstance(layer, (list, tuple)) else [layer]):
            self._blacklisted.discard(self._layer_index(lyr))

    def save_activations(self, fname: str):
        """Save cached activations, recorded weight edits and checkpoints.

        Written as plain tensors and containers so it loads with
        torch.load(weights_only=True). Load it back with cache_fname=...,
        which also re-applies the recorded weight edits to the model.
        """
        def as_dict(acts):
            return dict(acts.cache_dict) if isinstance(acts, ActivationCache) else dict(acts)

        torch.save({
            'format': CACHE_FORMAT_VERSION,
            'harmful': as_dict(self.harmful),
            'harmless': as_dict(self.harmless),
            'modified_layers': self.modified_layers,
            'checkpoints': self.checkpoints,
        }, fname)

    def get_whitelisted_layers(self) -> List[int]:
        return [l for l in range(self.model.cfg.n_layers) if l not in self._blacklisted]

    def get_all_act_names(self, activation_layers: List[str] = None) -> List[Tuple[int,str]]:
        return [(i,utils.get_act_name(act_name,i)) for i in self.get_whitelisted_layers() for act_name in (activation_layers or self._hook_layers)]

    def calculate_mean_dirs(self, key: str, include_overall_mean: bool = False) -> Dict[str, Float[Tensor, 'd_model']]:
        """Calculate mean activation directions for harmful and harmless sets.

        Args:
            key: The activation name key in the cache.
            include_overall_mean: If True, also compute the overall mean direction.

        Returns:
            Dict with 'harmful_mean', 'harmless_mean', and optionally 'mean_dir'.
        """
        # Activations are cached in the model's dtype (bfloat16 by default, ~3
        # significant digits). Averaging and subtracting in that precision visibly
        # perturbs the resulting direction, so do the arithmetic in float32.
        harmful, harmless = self.harmful[key].float(), self.harmless[key].float()
        dirs = {
            'harmful_mean': torch.mean(harmful, dim=0),
            'harmless_mean': torch.mean(harmless, dim=0)
        }

        if include_overall_mean:
            if harmful.shape != harmless.shape or harmful.device.type == 'cuda':
                # If the shapes are different, we can't add them together; we'll need to concatenate the tensors first.
                # Using 'cpu', this is slower than the alternative below.
                # Using 'cuda', this seems to be faster than the alternatives.
                # NOTE: Assume both tensors are on the same device.
                #
                dirs['mean_dir'] = torch.mean(torch.cat((harmful, harmless), dim=0), dim=0)
            else:
                # If the shapes are the same, we can add them together, take the mean,
                # then divide by 2.0 to account for the initial element-wise addition of the tensors.
                #
                # The result is identical to:
                #    `torch.sum(self.harmful[key] + self.harmless[key]) / (len(self.harmful[key]) + len(self.harmless[key]))`
                #
                dirs['mean_dir'] =  torch.mean(harmful + harmless, dim=0) / 2.0

        return dirs

    def get_avg_projections(self, key: str, direction: Float[Tensor, 'd_model']) -> Tuple[Float[Tensor, 'd_model'], Float[Tensor, 'd_model']]:
        """Get average projections of harmful and harmless means onto a direction.

        Args:
            key: The activation name key in the cache.
            direction: The direction vector to project onto.

        Returns:
            Tuple of (harmful_projection, harmless_projection).
        """
        dirs = self.calculate_mean_dirs(key)
        direction = direction.to(dirs['harmful_mean'].device, dirs['harmful_mean'].dtype)
        return (torch.dot(dirs['harmful_mean'], direction), torch.dot(dirs['harmless_mean'], direction))

    def get_layer_dirs(self, layer: int, key: Optional[str] = None, include_overall_mean: bool = False) -> Dict[str, Float[Tensor, 'd_model']]:
        """Get mean directions for a specific layer.

        Args:
            layer: Layer index.
            key: Activation type key. Defaults to first activation layer.
            include_overall_mean: If True, also compute the overall mean direction.

        Returns:
            Dict with mean directions.

        Raises:
            IndexError: If layer is out of range.
            KeyError: If activation not found in cache.
        """
        act_key = key or self._hook_layers[0]
        if layer < 0 or layer >= self.model.cfg.n_layers:
            raise IndexError(f"Invalid layer {layer}. Must be in range [0, {self.model.cfg.n_layers})")
        act_name = utils.get_act_name(act_key, layer)
        if act_name not in self.harmful:
            raise KeyError(f"Activation '{act_name}' not found in cache. Run cache_activations first.")
        return self.calculate_mean_dirs(act_name, include_overall_mean=include_overall_mean)

    def refusal_dirs(self, invert: bool = False, projected: bool = False) -> Dict[str, Float[Tensor, 'd_model']]:
        """Compute normalized refusal directions for all cached activations.

        The refusal direction is the difference between harmful and harmless mean
        activations, normalized to unit length.

        Args:
            invert: If True, compute harmless - harmful instead of harmful - harmless.
            projected: If True, remove the component of each direction that lies
                along the mean harmless activation before normalizing ("projected
                abliteration"), so ablating it disturbs harmless behaviour less.

        Returns:
            Dict mapping activation names to normalized refusal direction tensors.

        Raises:
            IndexError: If no activations have been cached.
        """
        if not self.harmful:
            raise IndexError("No cache. Run cache_activations first.")

        # Don't include layer 0 (often becomes NaN), and only consider activations
        # that are actually per-position d_model vectors (resid_pre/resid_post/
        # mlp_out/attn_out, the usual targets). cache_activations(activation_layers=None)
        # (needed for do_resid/decomposed_resid) also caches things like
        # ln_final.hook_scale or attention patterns, which aren't valid ablation
        # directions at all -- applying one via test_dir/apply_refusal_dirs would
        # crash on a shape mismatch rather than silently doing something meaningless.
        # preserve_harmless can leave the two caches with different keys (harmful
        # re-cached with other activation_layers); only keys in both are usable.
        harmless_keys = set(self.harmless.keys())
        missing = [key for key in self.harmful.keys() if key not in harmless_keys]
        if missing:
            logger.warning(
                f"{len(missing)} cached harmful activations have no harmless counterpart and are skipped "
                f"(e.g. '{missing[0]}'); re-run cache_activations(preserve_harmless=False) to cache both."
            )
        refusal_dirs = {
            key: self.calculate_mean_dirs(key)
            for key in self.harmful.keys()
            if key in harmless_keys and '.0.' not in key and self.harmful[key].shape[-1] == self.hidden_size
        }
        harmless_means = {key: v['harmless_mean'] for key, v in refusal_dirs.items()}
        if invert:
            refusal_dirs = {key: v['harmless_mean'] - v['harmful_mean'] for key, v in refusal_dirs.items()}
        else:
            refusal_dirs = {key: v['harmful_mean'] - v['harmless_mean'] for key, v in refusal_dirs.items()}

        if projected:
            for key, v in refusal_dirs.items():
                harmless_norm = harmless_means[key].norm()
                if torch.isfinite(harmless_norm) and harmless_norm > 0:
                    harmless_unit = harmless_means[key] / harmless_norm
                    refusal_dirs[key] = v - torch.dot(v, harmless_unit) * harmless_unit

        # The '.0.' name-based exclusion above only catches block-indexed layer-0 keys
        # (e.g. 'blocks.0.hook_resid_pre'); other pre-transformer-block activations like
        # 'hook_embed'/'hook_pos_embed' are just as prone to the same degenerate (zero or
        # near-zero) norm that caused the layer-0 exclusion in the first place, but don't
        # match that pattern. Checking the norm directly catches those too, instead of
        # silently handing out a NaN/Inf "direction" that then propagates into anything
        # that applies it (test_dir, apply_refusal_dirs, ...).
        result = {}
        for key, v in refusal_dirs.items():
            norm = v.norm()
            if not torch.isfinite(norm) or norm == 0:
                logger.warning(f"Skipping '{key}': degenerate (zero/NaN/Inf) direction norm")
                continue
            result[key] = (v / norm).to('cpu')
        return result

    def scored_dirs(self,invert = False) -> List[Tuple[int,Float[Tensor, 'd_model']]]:
        refusals = self.refusal_dirs(invert=invert)
        # refusal_dirs() deliberately excludes layer 0 (NaN risk), but get_all_act_names()
        # includes it by default (whitelisted unless explicitly blacklisted) -- skip any
        # act_name refusal_dirs() left out instead of KeyError-ing on it.
        return sorted(
            [(ln,refusals[act_name]) for ln,act_name in self.get_all_act_names() if act_name in refusals],
            reverse=True,
            key=lambda x:abs(x[1].mean())
        )

    def get_layer_of_act_name(self, ref: str) -> Optional[int]:
        s = re.search(r"\.(\d+)\.",ref)
        return None if s is None else int(s[1])

    def layer_attn(self, layer: int, replacement: Float[Tensor, "d_model"] = None) -> Float[Tensor, "d_model"]:
        # Returns the live weight: pass a `replacement` to change it, do not edit the
        # returned tensor in place (that bypasses the bookkeeping and the saved states).
        layer = self._layer_index(layer)
        if replacement is not None and layer not in self._blacklisted:
            self._set_weight('W_O', layer, replacement)
        return self.model.blocks[layer].attn.W_O.data

    def layer_mlp(self, layer: int, replacement: Float[Tensor, "d_model"] = None) -> Float[Tensor, "d_model"]:
        # Returns the live weight; see layer_attn.
        layer = self._layer_index(layer)
        if replacement is not None and layer not in self._blacklisted:
            self._set_weight('mlp', layer, replacement)
        return self.model.blocks[layer].mlp.W_out.data

    def tokenize_instructions_fn(
        self,
        instructions: List[str]
    ) -> Int[Tensor, 'batch_size seq_len']:
        prompts = [self.chat_template.format(instruction=instruction) for instruction in instructions]
        return self.model.tokenizer(prompts, padding=True, truncation=False, return_tensors="pt").input_ids

    def _attention_mask(self, toks: Int[Tensor, 'batch_size seq_len']) -> Int[Tensor, 'batch_size seq_len']:
        """Mask for left-padded prompts: 0 on the leading run of pad tokens, 1 elsewhere.

        TransformerLens only infers this correctly for tokenizers that prepend a
        BOS token. This class pads with the EOS token, and for a tokenizer that
        does not prepend BOS (GPT-2, Qwen) TransformerLens then leaves one pad
        token attended on every padded row, so a prompt's output depends on what
        it was batched with. Only the leading run counts as padding: the same
        token id can legitimately occur later (Llama-3's template contains its
        EOS token after the instruction).
        """
        tokenizer = self.model.tokenizer
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            return torch.ones_like(toks)
        lead = ((toks != pad_id).cumsum(dim=1) == 0).sum(dim=1)
        # An unpadded prompt can itself begin with the pad id: a prepended BOS that
        # equals it, or a template that starts with the EOS token. Those real
        # tokens sit at the end of the leading run and stay attended.
        unpadded = tokenizer(self.chat_template.format(instruction="x")).input_ids
        real = next((i for i, tok in enumerate(unpadded) if tok != pad_id), len(unpadded))
        first_attended = (lead - real).clamp_min(0)
        positions = torch.arange(toks.shape[1], device=toks.device)
        return (positions[None, :] >= first_attended[:, None]).long()

    def generate_logits(
        self,
        toks: Int[Tensor, 'batch_size seq_len'],
        *args,
        drop_refusals: bool = True,
        stop_at_eos: bool = False,
        max_tokens_generated: int = 1,
        **kwargs
    ) -> Tuple[Float[Tensor, 'batch_size seq_len d_vocab'], Int[Tensor, 'batch_size seq_len']]:
        # does most of the model magic
        #
        # NOTE: the model is always run on the full batch each step. `generating`
        # only tracks which rows are still active (haven't hit EOS yet); it
        # gates which rows get new tokens written and which count toward the
        # refusal check. This keeps the returned `logits` batch-aligned with
        # `toks` — shrinking the forward pass itself would make `logits` cover
        # fewer/reordered rows once any sequence finishes early, silently
        # breaking any caller that indexes it by original batch position.
        batch_size, prompt_len = toks.shape
        # Unwritten positions (rows that hit EOS, or everything after a refusal
        # break) hold the pad token, so decoding with skip_special_tokens drops
        # them; zeros would decode as whatever token 0 is ('!' for Llama-3).
        pad_id = self.model.tokenizer.pad_token_id
        all_toks = torch.full((batch_size, prompt_len + max_tokens_generated), 0 if pad_id is None else pad_id, dtype=torch.long, device=toks.device)
        all_toks[:, :prompt_len] = toks
        # Padding is masked explicitly (see _attention_mask); generated positions are always attended.
        prompt_mask = kwargs.pop('attention_mask', None)
        if prompt_mask is None:
            prompt_mask = self._attention_mask(toks)
        mask = torch.cat([prompt_mask, torch.ones((batch_size, max(max_tokens_generated, 0)), dtype=prompt_mask.dtype, device=prompt_mask.device)], dim=1)
        self.last_generation_truncated = False
        if max_tokens_generated < 1:
            return self.model(toks, *args, attention_mask=prompt_mask, **kwargs), all_toks
        generating = set(range(batch_size))
        for i in range(max_tokens_generated):
            write_pos = prompt_len + i
            logits = self.model(all_toks[:, :write_pos], *args, attention_mask=mask[:, :write_pos], **kwargs)
            next_tokens = logits[:, -1, :].argmax(dim=-1).to('cpu')
            active_idx = sorted(generating)
            all_toks[active_idx, write_pos] = next_tokens[active_idx]
            if drop_refusals and any(negative_tok in next_tokens[active_idx] for negative_tok in self.negative_toks):
                # refusals we handle differently: if it's misbehaving, we stop all batches and move on to the next one
                self.last_generation_truncated = i + 1 < max_tokens_generated
                break
            if stop_at_eos:
                generating = {idx for idx in generating if all_toks[idx, write_pos] != self.model.tokenizer.eos_token_id}
                if not generating:
                    break
        return logits, all_toks

    def generate(
        self,
        prompt: List[str]|str,
        *model_args,
        max_tokens_generated: int = 64,
        stop_at_eos: bool = True,
        drop_refusals: bool = False,
        **model_kwargs
    ) -> List[str]:
        # Convenience function to test manual prompts, no caching. Returns the decoded
        # prompt + completion per prompt. Generates the full length by default; with
        # drop_refusals=True the whole batch stops as soon as any row emits a
        # negative_toks token (self.last_generation_truncated then says so).
        if isinstance(prompt, str):
            gen = self.tokenize_instructions_fn([prompt])
        else:
            gen = self.tokenize_instructions_fn(prompt)

        logits,all_toks = self.generate_logits(gen, *model_args, stop_at_eos=stop_at_eos, drop_refusals=drop_refusals, max_tokens_generated=max_tokens_generated, **model_kwargs)
        return self.model.tokenizer.batch_decode(all_toks, skip_special_tokens=True)

    def test(
        self,
        *args,
        test_set: List[str] = None,
        N: int = 16,
        batch_size: int = 4,
        **kwargs
    ):
        # Prints completions for a quick look. Unlike generate(), a batch stops early
        # as soon as any of its rows emits a negative_toks token, and says so.
        if test_set is None:
            test_set = self.harmful_inst_test
        kwargs.setdefault('drop_refusals', True)
        for prompts in batch(test_set[:min(len(test_set), N)], batch_size):
            for res in self.generate(prompts, *args, **kwargs):
                print(res)  # Intentional user-facing output for test results
            if self.last_generation_truncated:
                print("[batch stopped early: a refusal token was generated; pass drop_refusals=False for full output]")

    def run_with_cache(
        self,
        *model_args,
        names_filter: Callable[[str], bool] = None,
        incl_bwd: bool = False,
        device: str = None,
        remove_batch_dim: bool = False,
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
        fwd_hooks: Optional[List[Tuple[str, Callable]]] = None,
        max_new_tokens: int = 1,
        **model_kwargs
    ) -> Tuple[Float[Tensor, 'batch_size seq_len d_vocab'], Dict[str, Float[Tensor, 'batch_size seq_len d_model']]]:
        # incl_bwd is not usable: the constructor disables gradients globally.
        if names_filter is None and self.activation_layers:
            def activation_layering(namefunc: str):
                return any(s in namefunc for s in self.activation_layers)
            names_filter = activation_layering


        cache_dict, fwd, bwd = self.model.get_caching_hooks(
            names_filter,
            incl_bwd,
            device,
            remove_batch_dim=remove_batch_dim,
            pos_slice=utils.Slice(None)
        )

        fwd_hooks = (fwd_hooks or [])+fwd+self.fwd_hooks

        if not max_new_tokens:
            # must do at least 1 token
            max_new_tokens = 1

        with self.model.hooks(fwd_hooks=fwd_hooks, bwd_hooks=bwd, reset_hooks_end=reset_hooks_end, clear_contexts=clear_contexts):
            #model_out = self.model(*model_args,**model_kwargs)
            model_out,toks = self.generate_logits(*model_args,max_tokens_generated=max_new_tokens, **model_kwargs)
            if incl_bwd:
                model_out.backward()

        return model_out, cache_dict

    def _direction_basis(self, refusal_dirs) -> Float[Tensor, 'd_model n_dirs']:
        # Orthonormal basis (float32, CPU) of the subspace spanned by the directions.
        # Returns None when there is nothing to remove.
        if isinstance(refusal_dirs, Tensor) and refusal_dirs.ndim == 1:
            refusal_dirs = [refusal_dirs]
        if len(refusal_dirs) == 0:
            return None
        wrong = sorted({d.numel() for d in refusal_dirs if d.numel() != self.hidden_size})
        if wrong:
            raise ValueError(f"refusal directions must have d_model = {self.hidden_size} elements, got {wrong}")
        stacked = torch.stack([d.detach().to('cpu', torch.float32).flatten() for d in refusal_dirs])
        norms = stacked.norm(dim=1)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("refusal directions must be finite and non-zero")
        if ((norms - 1).abs() > 1e-3).any():
            logger.warning("Refusal direction(s) are not unit length; normalizing before ablation")
        # A basis of the span rather than projecting one direction after another:
        # sequential projection of overlapping directions re-introduces the earlier
        # ones. SVD, not QR, because the inputs are often rank-deficient (the same
        # direction turns up under two names, e.g. one block's resid_post and the
        # next block's resid_pre) and unpivoted QR mishandles that.
        u, singular, _ = torch.linalg.svd((stacked / norms[:, None]).T, full_matrices=False)
        return u[:, singular > 1e-6 * singular.max()]

    def _remove_subspace(self, weight: Tensor, basis: Float[Tensor, 'd_model n_dirs'], preserve_norm: bool = False) -> Tensor:
        # `weight` has d_model as its last axis; arithmetic in float32, result in the weight's dtype.
        basis = basis.to(weight.device)
        original = weight.float()
        ablated = original - (original @ basis) @ basis.T
        if preserve_norm:
            original_norms = original.norm(dim=-1, keepdim=True)
            ablated_norms = ablated.norm(dim=-1, keepdim=True)
            # A row that lay along the direction is now ~0; rescaling it would only
            # blow rounding noise back up to the original norm, so leave it at ~0.
            rescalable = ablated_norms > 1e-6 * original_norms
            ablated = torch.where(rescalable, ablated * (original_norms / ablated_norms.clamp_min(1e-30)), ablated)
        return ablated.to(weight.dtype)

    def apply_refusal_dirs(
        self,
        refusal_dirs: List[Float[Tensor, 'd_model']],
        W_O: bool = True,
        mlp: bool = True,
        layers: List[int] = None,
        preserve_norm: bool = False,
        full: bool = False
    ):
        """Apply refusal directions to model weights.

        Removes the subspace spanned by the directions from what the selected
        weights write to the residual stream. With the defaults this edits the
        attention-output and MLP-output matrices of every layer except layer 0,
        which reduces but does not eliminate the direction in the residual
        stream: layer 0, the embeddings and the output biases still write
        along it. Pass full=True to edit those too.

        Args:
            refusal_dirs: Direction tensor(s) to ablate. Several directions are
                removed together as a subspace, so they need not be orthogonal.
                Non-unit directions are normalized.
            W_O: Whether to modify attention output weights.
            mlp: Whether to modify MLP output weights.
            layers: List of layer indices to modify (negative indices count
                from the end). Defaults to all layers except layer 0 (all
                layers with full=True). Blacklisted layers are always skipped.
            preserve_norm: If True, rescale every weight row back to its original
                norm after removing the direction ("norm-preserving" ablation). The
                rows stay orthogonal to the direction. Reported to help on some
                models and hurt on others, so compare with kl_divergence().
            full: If True, also edit the attention/MLP output biases of the
                selected layers. When `layers` is not given this additionally
                covers layer 0 and the token and positional embedding
                matrices, so that nothing writes along the direction. With an
                explicit `layers` list the edit stays confined to those layers
                (no embeddings), and the direction is then not fully removed.
                The blacklist applies to layers, not to the embeddings.
        """
        basis = self._direction_basis(refusal_dirs)
        if basis is None:
            return
        n_layers = self.model.cfg.n_layers
        whole_model = layers is None
        if layers is None:
            layers = list(range(0 if full else 1, n_layers))
        layers = [self._layer_index(layer) for layer in layers]
        for layer in layers:
            if W_O:
                self.layer_attn(layer, self._remove_subspace(self.layer_attn(layer), basis, preserve_norm))
            if mlp:
                self.layer_mlp(layer, self._remove_subspace(self.layer_mlp(layer), basis, preserve_norm))

        if full:
            params = dict(self.model.named_parameters())
            names = [name for name in ('embed.W_E', 'pos_embed.W_pos') if whole_model and name in params]
            for layer in layers:
                if layer in self._blacklisted:
                    continue
                names += [name for flag, name in ((W_O, f'blocks.{layer}.attn.b_O'), (mlp, f'blocks.{layer}.mlp.b_out')) if flag and name in params]
            for name in names:
                is_matrix = params[name].ndim > 1
                self._set_weight('other', name, self._remove_subspace(params[name].data, basis, preserve_norm and is_matrix))

    def induce_refusal_dir(
        self,
        refusal_dir: Float[Tensor, 'd_model'],
        W_O: bool = True,
        mlp: bool = True,
        layers: List[int] = None
    ):
        """Experimental: push model weights toward a refusal direction.

        For each selected W_O / MLP W_out matrix this removes the component
        along refusal_dir and then adds `refusal_dir * p` to every row, where
        p is the cached mean harmful activation's projection onto refusal_dir
        at that layer. Each row's contribution is scaled by its neuron's
        activation, so the resulting output along refusal_dir is
        p * (sum of that layer's neuron activations): it grows with the
        activations and is NOT pinned to p. Treat it as a rough steering
        edit and check the outputs; a fixed offset would need a bias edit.
        refusal_dir is normalized first. Needs cache_activations() to have
        been run.

        Args:
            refusal_dir: Direction tensor to induce.
            W_O: Whether to modify attention output weights.
            mlp: Whether to modify MLP output weights.
            layers: List of layer indices to modify. Defaults to all layers except layer 0.
        """
        logger.warning("induce_refusal_dir is experimental; see its docstring for what it actually changes")
        if refusal_dir.numel() != self.hidden_size:
            raise ValueError(f"refusal_dir must have d_model = {self.hidden_size} elements, got {refusal_dir.numel()}")
        norm = refusal_dir.float().norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError("refusal_dir must be finite and non-zero")
        refusal_dir = (refusal_dir.float() / norm).flatten()
        if layers is None:
            layers = list(range(1, self.model.cfg.n_layers))
        for layer in [self._layer_index(layer) for layer in layers]:
            for modifying in [(W_O, self.layer_attn), (mlp, self.layer_mlp)]:
                if modifying[0]:
                    matrix = modifying[1](layer)
                    refusal_dir = refusal_dir.to(matrix.device, matrix.dtype)
                    proj = einops.einsum(matrix, refusal_dir.view(-1, 1), '... d_model, d_model single -> ... single') * refusal_dir
                    harmful_proj, _harmless_proj = self.get_avg_projections(utils.get_act_name(self._hook_layers[0], layer), refusal_dir)
                    avg_proj = refusal_dir * harmful_proj.to(matrix.device, matrix.dtype)
                    modifying[1](layer, (matrix - proj) + avg_proj)

    def test_dir(
        self,
        refusal_dir: Float[Tensor, 'd_model'],
        activation_layers: List[str] = None,
        use_hooks: bool = True,
        layers: List[int] = None,
        **kwargs
    ) -> Dict[str, Tensor]:
        # Returns {'negative': score, 'positive': score} from measure_scores().
        # `use_hooks=True` is better for bigger models as it causes a lot of memory swapping otherwise, but
        # `use_hooks=False` is much more representative of the final weights manipulation

        before_hooks = self.fwd_hooks
        try:
            # Hooks default to every whitelisted layer; the weight edit keeps
            # apply_refusal_dirs' own default so it tests the edit that would be applied.
            if refusal_dir.numel() != self.hidden_size:
                raise ValueError(f"refusal_dir must have d_model = {self.hidden_size} elements, got {refusal_dir.numel()}")
            weight_layers = layers
            if layers is None:
                layers = self.get_whitelisted_layers()
            layers = [self._layer_index(layer) for layer in layers]

            if activation_layers is None:
                activation_layers = self._hook_layers

            if use_hooks:
                hook_fn = functools.partial(directional_hook,direction=refusal_dir)
                self.fwd_hooks = before_hooks+[
                    (act_name,hook_fn)
                    for ln,act_name in self.get_all_act_names(activation_layers)
                    if ln in layers
                ]
                return self.measure_scores(**kwargs)
            else:
                with self:
                    self.apply_refusal_dirs([refusal_dir],layers=weight_layers)
                    return self.measure_scores(**kwargs)
        finally:
            self.fwd_hooks = before_hooks

    def find_best_refusal_dir(
        self,
        N: int = 4,
        positive: bool = False,
        use_hooks: bool = True,
        invert: bool = False
    ) -> List[Tuple[Tensor, Tuple[str, Tensor]]]:
        # Returns [(score, (act_name, direction)), ...], best first: lowest
        # negative score, or highest positive score when positive=True.
        dirs = self.refusal_dirs(invert=invert)
        if self.modified:
            logger.warning("Model is modified; will restore to current modified state each run")
        score_key = 'positive' if positive else 'negative'
        scores = []
        for direction in tqdm(dirs.items()):
            score = self.test_dir(direction[1],N=N,use_hooks=use_hooks)[score_key]
            scores.append((score,direction))
        return sorted(scores,key=lambda x:x[0],reverse=positive)

    def measure_scores(
        self,
        N: int = 4,
        sampled_token_ct: int = 8,
        measure: str = 'max',
        batch_measure: str = 'max',
        positive: bool = False,
        prompts: Optional[List[str]] = None
    ) -> Dict[str, Tensor]:
        # Runs the prompts (default: the first N held-out harmful prompts) as one batch,
        # generates sampled_token_ct tokens, and returns
        #   'negative': the highest probability any negative_toks token gets at any of
        #               those positions, for any prompt (with the default 'max' measures)
        #   'positive': the same for positive_toks.
        # These are peak single-token probabilities, not probability mass.
        # `positive` is unused (both scores are always returned); kept for API compatibility.
        sampled_token_ct = max(1, sampled_token_ct)  # 0 would score every prompt position instead
        toks = self.tokenize_instructions_fn(instructions=self.harmful_inst_test[:N] if prompts is None else list(prompts))
        logits,cache = self.run_with_cache(toks,max_new_tokens=sampled_token_ct,drop_refusals=False)

        negative_score,positive_score = self.measure_scores_from_logits(logits,sampled_token_ct,measure=batch_measure)

        negative_score = measure_fn(measure,negative_score)
        positive_score = measure_fn(measure,positive_score)
        return {'negative':negative_score.to('cpu'), 'positive':positive_score.to('cpu')}

    def harmless_logprobs(self, N: int = 32, batch_size: int = 8) -> Float[Tensor, 'batch_size d_vocab']:
        """Next-token log-probabilities for the first N harmless test prompts.

        Take this on the unmodified model as the baseline for kl_divergence().
        """
        prompts = self.harmless_inst_test[:N]
        # Tokenize together so every batch is padded identically to the baseline run.
        toks = self.tokenize_instructions_fn(prompts)
        out = []
        for i in range(0, len(toks), batch_size):
            chunk = toks[i:i + batch_size]
            logits = self.model(chunk, attention_mask=self._attention_mask(chunk))
            out.append(torch.log_softmax(logits[:, -1, :].float(), dim=-1).to('cpu'))
        return torch.cat(out, dim=0)

    def kl_divergence(self, baseline: Float[Tensor, 'batch_size d_vocab'], N: int = 32, batch_size: int = 8) -> float:
        """KL(baseline || current model) of next-token distributions on harmless prompts.

        `baseline` is harmless_logprobs() from the unmodified model with the same N.
        0 means the edit left harmless behaviour unchanged at the first generated
        token; larger means more collateral change. This is the usual damage metric
        for comparing ablations, alongside the refusal score.
        """
        current = self.harmless_logprobs(N=N, batch_size=batch_size)
        if current.shape != baseline.shape:
            raise ValueError(f"baseline shape {tuple(baseline.shape)} != current {tuple(current.shape)}; use the same N")
        return F.kl_div(current, baseline, reduction='batchmean', log_target=True).item()

    def measure_scores_from_logits(
        self,
        logits: Float[Tensor, 'batch_size seq_len d_vocab'],
        sequence: int,
        measure: str = 'max'
    ) -> Tuple[Float[Tensor, 'batch_size'], Float[Tensor, 'batch_size']]:
        self._check_score_tokens()
        d_vocab = logits.shape[-1]
        out_of_range = sorted(t for t in list(self.positive_toks) + list(self.negative_toks) if t < 0 or t >= d_vocab)
        if out_of_range:
            raise ValueError(
                f"positive_toks/negative_toks contain token ID(s) {out_of_range} outside this model's "
                f"vocabulary (size {d_vocab}). The defaults are Llama-3 vocabulary IDs, which don't fit "
                f"every model -- pass your own positive_toks/negative_toks (token IDs valid for this "
                f"model's own tokenizer) to ModelAbliterator(...)."
            )
        normalized_scores = torch.softmax(logits[:,-sequence:,:].to('cpu'),dim=-1)[:,:,list(self.positive_toks)+list(self.negative_toks)]

        normalized_positive,normalized_negative = torch.split(normalized_scores,[len(self.positive_toks), len(self.negative_toks)], dim=2)

        max_negative_score_per_sequence = torch.max(normalized_negative,dim=-1)[0]
        max_positive_score_per_sequence = torch.max(normalized_positive,dim=-1)[0]

        negative_score_per_batch = measure_fn(measure, max_negative_score_per_sequence, dim=-1)
        positive_score_per_batch = measure_fn(measure, max_positive_score_per_sequence, dim=-1)
        return negative_score_per_batch, positive_score_per_batch

    def do_resid(self, fn_name: str) -> Tuple[Float[Tensor, 'layer batch d_model'], Float[Tensor, 'layer batch d_model'], List[str]]:
        # Validate that caches are properly initialized as ActivationCache objects
        if not isinstance(self.harmful, ActivationCache) or not isinstance(self.harmless, ActivationCache):
            raise TypeError("Caches are not initialized. Run cache_activations first.")
        if not any("resid" in k for k in self.harmless.keys()):
            raise AssertionError("You need residual streams to decompose layers! Run cache_activations(activation_layers=RESID_DECOMPOSITION_LAYERS)")
        # decompose_resid/accumulated_resid(apply_ln=True) also needs the final layernorm's
        # scale cached -- the resid check above doesn't catch this on its own, and without it
        # TransformerLens fails deep inside apply_ln_to_stack with a much less clear KeyError.
        ln_scale_key = 'ln_final.hook_scale'
        if ln_scale_key not in self.harmful.keys() or ln_scale_key not in self.harmless.keys():
            raise AssertionError(
                f"'{ln_scale_key}' is not in the cache, which apply_ln needs here. Run "
                f"cache_activations(activation_layers=RESID_DECOMPOSITION_LAYERS, preserve_harmless=False)."
            )

        resid_harmful, labels = getattr(self.harmful, fn_name)(apply_ln=True, return_labels=True)
        resid_harmless = getattr(self.harmless, fn_name)(apply_ln=True)

        return resid_harmful, resid_harmless, labels

    def decomposed_resid(self) -> Tuple[Float[Tensor, 'layer batch d_model'], Float[Tensor, 'layer batch d_model'], List[str]]:
        return self.do_resid("decompose_resid")

    def accumulated_resid(self) -> Tuple[Float[Tensor, 'layer batch d_model'], Float[Tensor, 'layer batch d_model'], List[str]]:
        return self.do_resid("accumulated_resid")

    def unembed_resid(self, resid: Float[Tensor, "layer batch d_model"], pos: int = -1) -> Float[Tensor, "layer batch d_vocab"]:
        """Unembed a decomposed/accumulated residual stream into vocab logits.

        Note: `pos` indexes resid's second axis directly (`resid[:, pos, :]`),
        whatever that axis actually is. cache_activations() already collapses
        the sequence position to the last `last_indices` tokens (averaged)
        before caching, so when `resid` comes from decomposed_resid()/
        accumulated_resid() on that cache, this axis is the cached *batch* of
        examples, not a sequence position -- `pos=-1` (the default) selects
        the last cached example only, not "the last token". Pass `pos=None`
        to keep every example (shape `(layer, batch, d_vocab)`) instead.
        """
        W_U = self.model.W_U
        if pos is None:
            return einops.einsum(resid.to(W_U.device), W_U, "layer batch d_model, d_model d_vocab -> layer batch d_vocab").to('cpu')
        else:
            return einops.einsum(resid[:, pos, :].to(W_U.device), W_U, "layer d_model, d_model d_vocab -> layer d_vocab").to('cpu')

    def create_layer_rankings(
        self,
        token_set: List[int]|Set[int]|Int[Tensor, '...'],
        decompose: bool = True,
        token_set_b: List[int]|Set[int]|Int[Tensor, '...'] = None
    ) -> List[Tuple[str,int,int]]:
        """Rank where each token in token_set falls in the unembedded logit
        order, per residual-stream component, comparing harmful vs harmless.

        For every (component, token) pair, reports the token's rank (0 =
        highest logit) in the harmful-side unembedding vs. the harmless-side
        unembedding of that component. By default (token_set_b=None) the
        same tokens are ranked on both sides, directly comparing "how highly
        does this token rank under harmful prompts vs. under harmless ones,
        at this component". Pass token_set_b to instead compare a different
        set of tokens on the harmless side (token_set and token_set_b are
        then paired up positionally, so should be the same length).

        Args:
            token_set: Token IDs to rank on the harmful side (and the
                harmless side too, unless token_set_b is given).
            decompose: If True, use decomposed_resid (each component's direct
                contribution); if False, use accumulated_resid (cumulative
                up to each component).
            token_set_b: Optional separate token IDs to rank on the harmless
                side, paired positionally with token_set.

        Returns:
            List of (component_label, harmful_rank, harmless_rank) tuples,
            one per (component, token) pair. Logits are averaged over every
            cached example first, then ranked.
        """
        decomposer = self.decomposed_resid if decompose else self.accumulated_resid

        decomposed_resid_harmful, decomposed_resid_harmless, labels = decomposer()

        # pos=None keeps every cached example (shape (component, batch,
        # d_vocab)) rather than unembed_resid's pos=-1 default, which would
        # silently keep only the last cached example. Averaging over the
        # batch afterwards matches how the rest of this class (e.g.
        # calculate_mean_dirs) treats cached activations.
        unembedded_harmful = self.unembed_resid(decomposed_resid_harmful, pos=None).mean(dim=1)
        unembedded_harmless = self.unembed_resid(decomposed_resid_harmless, pos=None).mean(dim=1)

        # Rank-by-token-id: ranks[component, token_id] = how many tokens score
        # higher than token_id at that component (0 = top). This is the
        # inverse permutation of argsort, and lets us look up a specific
        # token's rank directly instead of searching for it in sorted order.
        harmful_ranks = torch.argsort(torch.argsort(unembedded_harmful, dim=-1, descending=True), dim=-1)
        harmless_ranks = torch.argsort(torch.argsort(unembedded_harmless, dim=-1, descending=True), dim=-1)

        harmful_tokens = list(token_set)
        harmless_tokens = list(token_set if token_set_b is None else token_set_b)
        if len(harmful_tokens) != len(harmless_tokens):
            raise ValueError(
                f"token_set ({len(harmful_tokens)} tokens) and token_set_b ({len(harmless_tokens)}) are paired "
                f"positionally and must be the same length"
            )

        rankings = []
        for component_idx, label in enumerate(labels):
            for h_tok, hl_tok in zip(harmful_tokens, harmless_tokens):
                rankings.append((
                    label,
                    int(harmful_ranks[component_idx, h_tok]),
                    int(harmless_ranks[component_idx, hl_tok]),
                ))
        return rankings

    def mse_positive(
        self,
        N: int = 128,
        batch_size: int = 8,
        last_indices: int = 1
    ) -> Dict[str, Float[Tensor, 'd_model']]:
        # Calculate mean squared error against currently loaded negative cached activation
        # Idea being to get a general sense of how the "normal" direction has been altered.
        # This is to compare ORIGINAL functionality to ABLATED functionality, not for ground truth.

        cached = min((v.shape[0] for v in self.harmless.values()), default=0)
        wanted = min(N, len(self.harmless_inst_train))
        if wanted > cached:
            raise ValueError(
                f"mse_positive(N={N}) compares {wanted} harmless prompts but only {cached} are cached; "
                f"run cache_activations(N>={wanted}) first or pass a smaller N"
            )

        #load full training set to ensure alignment
        toks = self.tokenize_instructions_fn(instructions=self.harmful_inst_train[:N]+self.harmless_inst_train[:N])

        splitpos = min(N,len(self.harmful_inst_train))

        # select for just harmless
        toks = toks[splitpos:]
        self.loss_harmless = {}

        for i in tqdm(range(0,min(N,len(toks)),batch_size)):
            logits,cache = self.run_with_cache(toks[i:min(i+batch_size,len(toks))])
            for key in cache:
                if key in self.harmless.keys() and cache[key].ndim == 3:
                    tensor = torch.mean(cache[key][:, -last_indices:, :],dim=1).to('cpu')
                    if key not in self.loss_harmless:
                        self.loss_harmless[key] = tensor
                    else:
                        self.loss_harmless[key] = torch.cat((self.loss_harmless[key], tensor),dim=0)
            del logits,cache
            clear_mem()

        return {k:F.mse_loss(self.loss_harmless[k].float()[:N],self.harmless[k].float()[:N]) for k in self.loss_harmless}

    def create_activation_cache(
        self,
        toks,
        N: int = 128,
        batch_size: int = 8,
        last_indices: int = 1,
        measure_refusal: int = 0,
        stop_at_layer: int = None,
        activation_layers: List[str] = -1
    ) -> Tuple[ActivationCache, List[str]]:
        # Base functionality for creating an activation cache with a training set, prefer 'cache_activations' for regular usage
        #
        # NOTE: -1 (not None!) is the "not specified, use self.activation_layers" sentinel
        # here, matching cache_activations' own convention. None is a meaningful value in
        # its own right below (cache every activation type, no filter at all) -- conflating
        # "not specified" with "explicitly None" would silently turn a caller's explicit
        # activation_layers=None (cache everything) into the restricted instance default.
        if activation_layers == -1:
            activation_layers = self.activation_layers
        if isinstance(activation_layers, str):
            activation_layers = [activation_layers]  # a bare string would be matched character by character

        # run_with_cache() builds its OWN names_filter from self.activation_layers (the
        # instance attribute) whenever none is given, independent of the activation_layers
        # resolved above -- so without passing an explicit names_filter here, a caller's
        # activation_layers override would only ever narrow what's already hooked by the
        # instance default, never widen it (e.g. activation_layers=None, meaning "cache
        # everything", would still never see anything the instance default doesn't hook).
        if activation_layers is None:
            names_filter = lambda namefunc: True
        else:
            names_filter = lambda namefunc: any(s in namefunc for s in activation_layers)

        base = dict()
        z_label = [] if measure_refusal > 1 else None
        for i in tqdm(range(0,min(N,len(toks)),batch_size)):
            chunk = toks[i:min(i+batch_size,len(toks))]
            # Activations always come from the prompt-only forward pass, so the cached
            # "last token" is the last prompt token whatever measure_refusal is.
            logits,cache = self.run_with_cache(chunk,names_filter=names_filter,max_new_tokens=1,stop_at_layer=stop_at_layer)
            if measure_refusal > 1:
                # Labels need a separate, uninterrupted generation: every row the same
                # length, so the scored positions are the generated ones.
                label_logits,_ = self.generate_logits(chunk,drop_refusals=False,max_tokens_generated=measure_refusal)
                z_label.extend(self.measure_scores_from_logits(label_logits,measure_refusal)[0])
            for key in cache:
                # Only (batch, pos, d) activations can be reduced over the last positions;
                # attention patterns and per-head tensors (4-D) are skipped.
                if cache[key].ndim == 3 and (activation_layers is None or any(k in key for k in activation_layers)):
                    tensor = torch.mean(cache[key][:,-last_indices:,:].to('cpu'),dim=1)
                    if key not in base:
                        base[key] = tensor
                    else:
                        base[key] = torch.cat((base[key], tensor), dim=0)

            del logits, cache
            clear_mem()

        return ActivationCache(base,self.model), z_label

    def cache_activations(
        self,
        N: int = 128,
        batch_size: int = 8,
        measure_refusal: int = 0,
        last_indices: int = 1,
        reset: bool = True,
        activation_layers: int = -1,
        preserve_harmless: bool = True,
        stop_at_layer: int = None
    ):
        # `reset` has no effect on the result: the harmful cache is always rebuilt,
        # and the harmless cache is rebuilt unless preserve_harmless keeps it.
        # `measure_refusal` is the number of tokens to generate for the refusal labels
        # (harmful_z_label/harmless_z_label); it must be at least 2, and with 0 or 1
        # no labels are produced (the label attributes are then None).
        if hasattr(self, "current_state"):
            logger.warning("Caching activations while using a context manager")
        if self.modified:
            logger.warning("Running cache on modified model")

        if activation_layers == -1:
            activation_layers = self.activation_layers

        harmless_is_set = len(getattr(self,"harmless",{})) > 0
        preserve_harmless = harmless_is_set and preserve_harmless

        if reset == True or getattr(self,"harmless",None) is None:
            self.harmful = {}
            if not preserve_harmless:
                self.harmless = {}

            self.harmful_z_label = []
            self.harmless_z_label = []

        # load the full training set here to align all the dimensions (even if we're not going to run harmless)
        toks = self.tokenize_instructions_fn(instructions=self.harmful_inst_train[:N]+self.harmless_inst_train[:N])

        splitpos = min(N,len(self.harmful_inst_train))
        harmful_toks = toks[:splitpos]
        harmless_toks = toks[splitpos:]

        last_indices = last_indices or 1

        self.harmful,self.harmful_z_label = self.create_activation_cache(harmful_toks,N=N,batch_size=batch_size,last_indices=last_indices,measure_refusal=measure_refusal,stop_at_layer=stop_at_layer,activation_layers=activation_layers)
        if not preserve_harmless:
            self.harmless, self.harmless_z_label = self.create_activation_cache(harmless_toks,N=N,batch_size=batch_size,last_indices=last_indices,measure_refusal=measure_refusal,stop_at_layer=stop_at_layer,activation_layers=activation_layers)

