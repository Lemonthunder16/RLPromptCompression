import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class ActorCompressor:
    """
    Actor model: T5-small fine-tuned for prompt compression.
    This is the policy π(θ) in the RL setup.
    """

    def __init__(self, model_name="t5-small", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def compress_prompt(self, text, max_new_tokens=15, num_beams=4, length_penalty=2.0):
        """
        Compresses the input text into a shorter version using seq2seq generation.
        """
        input_text = "summarize: " + text
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True).to(self.device)

        outputs = self.model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
