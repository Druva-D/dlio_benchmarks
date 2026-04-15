#!/usr/bin/env python3
"""
Event Configuration Module
Centralized configuration for event matching and categorization in PFW files.
"""

from typing import Dict, List, Callable
from dataclasses import dataclass


@dataclass
class EventMatcher:
    """Configuration for matching events in PFW files."""
    cat: str  # Category field to match (exact match or prefix if cat_prefix=True)
    name: object  # Name field to match (str, list of str, or None to match any name)
    display_name: str  # Human-readable name for display
    cat_prefix: bool = False  # If True, match cat by prefix instead of exact match
    name_substring: bool = False  # If True, match name by substring instead of exact match


# Event type mappings - maps from a logical event type to matching criteria
EVENT_MAPPINGS: Dict[str, EventMatcher] = {
    'getitem': EventMatcher(
        cat='data_loader',
        name=['TorchDataset.__getitem__', 'SyntheticDataset.__getitem__'],
        display_name='__getitem__'
    ),
    'compute': EventMatcher(
        cat='ai_framework',
        name='TorchFramework.compute',
        display_name='TorchFramework.compute'
    ),
    'loopyield': EventMatcher(
        cat='data_loader',
        name='loop.yield',
        display_name='loop.yield'
    ),
    'memory_transfer': EventMatcher(
        cat='PyTorchLayers',
        name='PyTorchLayers.transform',
        display_name='Memory Transfer'
    ),
    'forward_pass': EventMatcher(
        cat='PyTorchLayers',
        name='PyTorchLayers.forward_pass',
        display_name='Forward Pass'
    ),
    'backward_pass': EventMatcher(
        cat='PyTorchLayers',
        name='PyTorchLayers.backward_pass',
        display_name='Backward Pass'
    ),
    # CUPTI memcpy events (DFTracer CUDA tracing)
    'memcpy_htod': EventMatcher(
        cat='CUDA_MEMCPY',
        name='MEMCPY_HtoD',
        display_name='Memcpy HtoD'
    ),
    'memcpy_dtoh': EventMatcher(
        cat='CUDA_MEMCPY',
        name='MEMCPY_DtoH',
        display_name='Memcpy DtoH'
    ),
    'memcpy_dtod': EventMatcher(
        cat='CUDA_MEMCPY',
        name='MEMCPY_DtoD',
        display_name='Memcpy DtoD'
    ),
    # NCCL collective operations (matched by kernel name substring)
    'nccl_allreduce': EventMatcher(
        cat='CUDA_KERNEL_',
        name='AllReduce',
        display_name='NCCL AllReduce',
        cat_prefix=True,
        name_substring=True
    ),
    'nccl_broadcast': EventMatcher(
        cat='CUDA_KERNEL_',
        name='Broadcast',
        display_name='NCCL Broadcast',
        cat_prefix=True,
        name_substring=True
    ),
    # CUPTI CUDA kernel events (all kernel launches)
    'cuda_kernel': EventMatcher(
        cat='CUDA_KERNEL_',
        name=None,  # Match any kernel name
        display_name='CUDA Kernel',
        cat_prefix=True
    ),
    # CUPTI CUDA runtime API events
    'cuda_runtime': EventMatcher(
        cat='RUNTIME',
        name=None,  # Match any CUDA_RUNTIME_* name
        display_name='CUDA Runtime'
    ),
}


def matches_event(event_data: dict, matcher: EventMatcher) -> bool:
    """
    Check if an event matches the given matcher criteria.

    Args:
        event_data: Dictionary containing event fields (name, cat, etc.)
        matcher: EventMatcher configuration to match against

    Returns:
        True if event matches, False otherwise
    """
    # Check category (prefix or exact match)
    event_cat = event_data.get('cat', '')
    if matcher.cat_prefix:
        if not event_cat.startswith(matcher.cat):
            return False
    else:
        if event_cat != matcher.cat:
            return False

    # name=None means match any name
    if matcher.name is None:
        return True

    # Check name (can be single string or list)
    event_name = event_data.get('name', '')

    # Substring matching (for NCCL kernels with mangled names)
    if matcher.name_substring:
        if isinstance(matcher.name, list):
            return any(substr in event_name for substr in matcher.name)
        else:
            return matcher.name in event_name

    # Exact matching
    if isinstance(matcher.name, list):
        return event_name in matcher.name
    else:
        return event_name == matcher.name


def get_event_types() -> List[str]:
    """
    Get list of all configured event types.

    Returns:
        List of event type keys
    """
    return list(EVENT_MAPPINGS.keys())


def get_display_name(event_type: str) -> str:
    """
    Get the display name for an event type.

    Args:
        event_type: Event type key

    Returns:
        Human-readable display name
    """
    if event_type in EVENT_MAPPINGS:
        return EVENT_MAPPINGS[event_type].display_name
    return event_type


def get_matcher(event_type: str) -> EventMatcher:
    """
    Get the matcher configuration for an event type.

    Args:
        event_type: Event type key

    Returns:
        EventMatcher configuration

    Raises:
        KeyError: If event_type is not configured
    """
    return EVENT_MAPPINGS[event_type]


# Event categories for analysis (which events to analyze overlaps with getitem)
# This excludes getitem itself since we analyze getitem-to-getitem separately
OVERLAP_ANALYSIS_EVENTS = [
    'compute',
    'loopyield',
    'memory_transfer',
    'forward_pass',
    'backward_pass',
    'nccl_allreduce',
    'nccl_broadcast',
    'memcpy_htod',
    'memcpy_dtoh',
    'memcpy_dtod',
    'cuda_kernel',
    'cuda_runtime',
]
