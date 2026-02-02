import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


class EfficientNetGPT2Captioner(nn.Module):
    def __init__(self, prefix_length: int = 1):
        super().__init__()
        self.prefix_length = prefix_length

        self.vision_backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.vision_backbone.classifier = nn.Identity()

        self.language_model = GPT2LMHeadModel.from_pretrained("gpt2")
        self.projection = nn.Linear(1280, self.language_model.config.n_embd * prefix_length)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        features = self.vision_backbone(images)
        prefix = self.projection(features).view(features.size(0), self.prefix_length, -1)

        token_embeddings = self.language_model.transformer.wte(input_ids)
        inputs_embeds = torch.cat([prefix, token_embeddings], dim=1)

        prefix_attention = torch.ones(input_ids.size(0), self.prefix_length, device=attention_mask.device, dtype=attention_mask.dtype)
        combined_attention = torch.cat([prefix_attention, attention_mask], dim=1)

        return self.language_model(inputs_embeds=inputs_embeds, attention_mask=combined_attention)

    @torch.no_grad()
    def generate_caption(self, image: torch.Tensor, tokenizer: GPT2TokenizerFast, prompt: str, max_new_tokens: int = 10):
        self.eval()
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        for _ in range(max_new_tokens):
            outputs = self.forward(image, input_ids, attention_mask)
            last_token_logits = outputs.logits[:, self.prefix_length + input_ids.size(1) - 1, :]
            next_token = torch.argmax(last_token_logits, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)

        return tokenizer.decode(input_ids[0])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EfficientNetGPT2Captioner(prefix_length=1).to(device)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    dummy_image = torch.randn(1, 3, 224, 224, device=device)

    prompt = "A photo of"
    caption = model.generate_caption(dummy_image, tokenizer, prompt, max_new_tokens=10)
    print("Generated caption:", caption)


if __name__ == "__main__":
    main()
