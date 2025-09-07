import torch
from torch import nn
from torch.optim import Adam
from actor.actor_model import ActorCompressor
from rewards.reward_function import compute_reward

device = "cuda" if torch.cuda.is_available() else "cpu"

# Simple Critic Network
class Critic(nn.Module):
    def __init__(self, hidden_size=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

class PromptCompressionTrainer:
    """
    Custom PPO-like trainer for prompt compression
    """
    def __init__(self, model_name="t5-small", lr=1e-5, critic_lr=1e-4):
        # Actor
        self.actor = ActorCompressor(model_name)
        self.actor_model = self.actor.model.to(device)
        self.tokenizer = self.actor.tokenizer

        # Critic
        self.critic = Critic().to(device)
        self.actor_optimizer = Adam(self.actor_model.parameters(), lr=lr)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=critic_lr)

    def train_step(self, prompt):
        # 1️⃣ Generate compressed prompt (teacher forcing version)
        input_text = "summarize: " + prompt
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, padding=True).to(device)
        
        outputs = self.actor_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"]
        )
        
        # Actor loss via language modeling loss
        actor_loss = outputs.loss  # this already has grad w.r.t. model parameters

        # 2️⃣ Generate compressed prompt for reward computation
        with torch.no_grad():
            output_ids = self.actor_model.generate(
                inputs["input_ids"],
                max_new_tokens=20,
                num_beams=4,
                early_stopping=True
            )
            compressed_prompt = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            reward = compute_reward(prompt, compressed_prompt)
            reward_tensor = torch.tensor([reward], dtype=torch.float32).to(device)

        # 3️⃣ Critic value (mean last hidden states)
        with torch.no_grad():
            last_hidden = self.actor_model.encoder(input_ids=inputs["input_ids"]).last_hidden_state.mean(dim=1)
        value = self.critic(last_hidden)

        # 4️⃣ Critic loss
        critic_loss = nn.MSELoss()(value, reward_tensor)

        # 5️⃣ Backprop
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return {
            "original": prompt,
            "compressed": compressed_prompt,
            "reward": reward,
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item()
        }
