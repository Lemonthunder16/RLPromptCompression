def compute_reward(original_prompt, compressed_prompt):
    """
    Reward = length reward + placeholder CoT score.
    Later, integrate AI critic feedback here.
    """
    # Reward shorter outputs
    length_score = max(0, (len(original_prompt) - len(compressed_prompt)) / len(original_prompt))

    # Placeholder for CoT consistency (replace with AI critic call)
    cot_score = 1.0 if compressed_prompt else 0.0

    return 0.5 * length_score + 0.5 * cot_score
