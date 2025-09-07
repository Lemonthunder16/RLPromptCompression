import torch

def load_actor(model_name="t5-small"):
    """
    Utility function to initialize and return ActorCompressor.
    """
    from actor.actor_model import ActorCompressor
    return ActorCompressor(model_name=model_name)

def batch_compress(actor, prompts, max_new_tokens=20):
    """
    Compress a batch of prompts using the Actor.
    """
    results = []
    for p in prompts:
        compressed = actor.compress_prompt(p, max_new_tokens=max_new_tokens)
        results.append({"original": p, "compressed": compressed})
    return results

def print_compression_results(results):
    """
    Nicely print compression results for inspection.
    """
    for r in results:
        print("\n---")
        print(f"Original   : {r['original']}")
        print(f"Compressed : {r['compressed']}")
