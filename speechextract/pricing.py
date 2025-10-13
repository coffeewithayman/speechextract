"""Pricing information for AI vision services."""

from datetime import datetime
from typing import Dict, Tuple


# Pricing last updated: January 2025
PRICING_LAST_UPDATED = "2025-01-13"

# Pricing per 1M tokens for vision models
# Note: Vision models typically charge by image count, not tokens
# We estimate tokens based on image resolution and model behavior

PROVIDER_PRICING = {
    'openai': {
        'model': 'gpt-4o',
        'input_per_million_tokens': 2.50,  # $2.50 per 1M input tokens
        'output_per_million_tokens': 10.00,  # $10.00 per 1M output tokens
        'base_tokens_per_image': 85,  # Base tokens for low-res image
        'detail_tokens_per_tile': 170,  # Additional tokens per 512x512 tile in high detail
        'tokens_per_text_request': 100,  # Estimated tokens for our prompt
        'tokens_per_response': 50,  # Estimated tokens for JSON response
        'pricing_url': 'https://openai.com/api/pricing/'
    },
    'google': {
        'model': 'gemini-1.5-flash',
        'input_per_million_tokens': 0.075,  # $0.075 per 1M input tokens (≤128K)
        'input_per_million_tokens_long': 0.15,  # $0.15 per 1M input tokens (>128K)
        'output_per_million_tokens': 0.30,  # $0.30 per 1M output tokens (≤128K)
        'output_per_million_tokens_long': 0.60,  # $0.60 per 1M output tokens (>128K)
        'tokens_per_image': 258,  # Estimated tokens per image
        'tokens_per_text_request': 100,  # Estimated tokens for our prompt
        'tokens_per_response': 50,  # Estimated tokens for JSON response
        'pricing_url': 'https://ai.google.dev/pricing'
    },
    'anthropic': {
        'model': 'claude-3-5-sonnet-20241022',
        'input_per_million_tokens': 3.00,  # $3.00 per 1M input tokens
        'output_per_million_tokens': 15.00,  # $15.00 per 1M output tokens
        'tokens_per_image': 1600,  # Approximate tokens per image (varies by size)
        'tokens_per_text_request': 100,  # Estimated tokens for our prompt
        'tokens_per_response': 50,  # Estimated tokens for JSON response
        'pricing_url': 'https://www.anthropic.com/pricing'
    }
}


def estimate_tokens_per_request(provider: str) -> Tuple[int, int]:
    """
    Estimate input and output tokens per API request.

    Returns:
        Tuple of (input_tokens, output_tokens)
    """
    pricing = PROVIDER_PRICING[provider]

    # Input tokens = text prompt + 2 images (reference + frame)
    if provider == 'openai':
        # OpenAI: base tokens per image + prompt
        input_tokens = (pricing['base_tokens_per_image'] * 2) + pricing['tokens_per_text_request']
    else:
        # Google/Anthropic: tokens per image * 2 + prompt
        input_tokens = (pricing['tokens_per_image'] * 2) + pricing['tokens_per_text_request']

    output_tokens = pricing['tokens_per_response']

    return input_tokens, output_tokens


def calculate_cost_estimate(provider: str, num_frames: int) -> Dict:
    """
    Calculate estimated cost for processing a given number of frames.

    Args:
        provider: AI service provider name
        num_frames: Number of video frames to process

    Returns:
        Dictionary with cost breakdown and estimates
    """
    if provider not in PROVIDER_PRICING:
        raise ValueError(f"Unknown provider: {provider}")

    pricing = PROVIDER_PRICING[provider]
    input_tokens_per_request, output_tokens_per_request = estimate_tokens_per_request(provider)

    # Total tokens for all frames
    total_input_tokens = input_tokens_per_request * num_frames
    total_output_tokens = output_tokens_per_request * num_frames

    # Calculate costs
    input_cost = (total_input_tokens / 1_000_000) * pricing['input_per_million_tokens']
    output_cost = (total_output_tokens / 1_000_000) * pricing['output_per_million_tokens']
    total_cost = input_cost + output_cost

    return {
        'provider': provider,
        'model': pricing['model'],
        'num_frames': num_frames,
        'input_tokens': total_input_tokens,
        'output_tokens': total_output_tokens,
        'total_tokens': total_input_tokens + total_output_tokens,
        'input_cost': input_cost,
        'output_cost': output_cost,
        'total_cost': total_cost,
        'cost_per_frame': total_cost / num_frames if num_frames > 0 else 0,
        'pricing_last_updated': PRICING_LAST_UPDATED,
        'pricing_url': pricing['pricing_url']
    }


def format_cost_estimate(estimate: Dict) -> str:
    """
    Format cost estimate as human-readable string.

    Args:
        estimate: Cost estimate dictionary from calculate_cost_estimate()

    Returns:
        Formatted string with cost breakdown
    """
    lines = [
        f"📊 Cost Estimate for {estimate['provider'].upper()} ({estimate['model']})",
        f"{'─' * 60}",
        f"Frames to process: {estimate['num_frames']:,}",
        f"",
        f"Token Usage:",
        f"  • Input tokens:  {estimate['input_tokens']:>12,} tokens",
        f"  • Output tokens: {estimate['output_tokens']:>12,} tokens",
        f"  • Total tokens:  {estimate['total_tokens']:>12,} tokens",
        f"",
        f"Estimated Cost:",
        f"  • Input cost:    ${estimate['input_cost']:>12.4f}",
        f"  • Output cost:   ${estimate['output_cost']:>12.4f}",
        f"  • Total cost:    ${estimate['total_cost']:>12.4f}",
        f"  • Cost per frame: ${estimate['cost_per_frame']:>11.6f}",
        f"",
        f"⚠️  This is an estimate. Actual costs may vary.",
        f"💰 Pricing last updated: {estimate['pricing_last_updated']}",
        f"🔗 Current pricing: {estimate['pricing_url']}"
    ]

    return '\n'.join(lines)


def get_pricing_info(provider: str) -> Dict:
    """Get pricing information for a specific provider."""
    if provider not in PROVIDER_PRICING:
        raise ValueError(f"Unknown provider: {provider}")

    pricing = PROVIDER_PRICING[provider].copy()
    pricing['pricing_last_updated'] = PRICING_LAST_UPDATED
    return pricing


def get_all_providers_comparison(num_frames: int) -> str:
    """
    Generate a comparison of costs across all providers.

    Args:
        num_frames: Number of frames to process

    Returns:
        Formatted comparison string
    """
    estimates = []
    for provider in PROVIDER_PRICING.keys():
        estimate = calculate_cost_estimate(provider, num_frames)
        estimates.append(estimate)

    # Sort by cost
    estimates.sort(key=lambda x: x['total_cost'])

    lines = [
        f"💰 Cost Comparison for {num_frames:,} Frames",
        f"{'─' * 60}",
        ""
    ]

    for estimate in estimates:
        lines.extend([
            f"{estimate['provider'].upper()} ({estimate['model']})",
            f"  Total Cost: ${estimate['total_cost']:.4f}",
            f"  Per Frame:  ${estimate['cost_per_frame']:.6f}",
            ""
        ])

    lines.extend([
        f"💰 Pricing last updated: {PRICING_LAST_UPDATED}",
        f"⚠️  Estimates may vary based on actual usage"
    ])

    return '\n'.join(lines)
