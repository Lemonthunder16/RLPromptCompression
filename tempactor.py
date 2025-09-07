from rl.ppo_trainer import PromptCompressionTrainer

training_prompts = [
    "Explain why the Earth orbits the Sun instead of the Sun orbiting the Earth.",
    "Describe the process of photosynthesis in simple terms.",
    "Why is the sky blue during the day but turns red during sunset?",
    "Summarize the causes of World War I in one short sentence."
]

def main():
    trainer = PromptCompressionTrainer()

    for epoch in range(3):  # small dry run
        print(f"\n=== Epoch {epoch+1} ===")
        for prompt in training_prompts:
            result = trainer.train_step(prompt)
            print("Original:", result["original"])
            print("Compressed:", result["compressed"])
            print("Reward:", result["reward"])
            print("-" * 50)

if __name__ == "__main__":
    main()
