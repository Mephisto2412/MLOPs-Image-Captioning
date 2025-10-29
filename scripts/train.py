# scripts/train.py
import argparse, os, time
import mlflow
import torch
from transformers import VisionEncoderDecoderModel, AutoTokenizer, AutoFeatureExtractor
from datasets import load_dataset
from PIL import Image
from torchvision.transforms import ToTensor, Resize, Compose

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default="data/")   # expects images + captions
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--output_dir", default="models/")
    return p.parse_args()

def simple_dataset(dataset_dir):
    # For speed: expect a text file captions.txt with lines "image.jpg\tA caption"
    pairs = []
    with open(os.path.join(dataset_dir, "captions.txt")) as f:
        for line in f:
            img, cap = line.strip().split("\t")
            pairs.append((os.path.join(dataset_dir, img), cap))
    return pairs

def main():
    args = parse_args()
    pairs = simple_dataset(args.dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Small pretrained model (encoder ViT + decoder GPT2 or BART — using common small variant)
    # For simplicity use "nlpconnect/vit-gpt2-image-captioning" if available
    model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    feature_extractor = AutoFeatureExtractor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model.to(device)

    mlflow.set_experiment("image-caption-smoke")
    with mlflow.start_run():
        mlflow.log_param("dataset_size", len(pairs))
        mlflow.log_param("epochs", args.epochs)
        # Very small training loop: loop through pairs, do teacher forcing with tokenizer
        optim = torch.optim.AdamW(model.parameters(), lr=1e-5)

        for epoch in range(args.epochs):
            total_loss = 0.0
            for i, (img_path, caption) in enumerate(pairs):
                # preprocess
                image = Image.open(img_path).convert("RGB")
                pixel_values = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)
                labels = tokenizer(caption, return_tensors="pt", truncation=True, padding="max_length", max_length=32).input_ids.to(device)
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                optim.zero_grad()
                loss.backward()
                optim.step()
                total_loss += loss.item()
                if (i+1) % 20 == 0:
                    print(f"Epoch {epoch} step {i+1} loss {loss.item()}")
            avg = total_loss / max(1, len(pairs))
            mlflow.log_metric("avg_loss", avg, step=epoch)
            print("Epoch", epoch, "avg_loss", avg)

        # Save model
        outdir = args.output_dir
        os.makedirs(outdir, exist_ok=True)
        model.save_pretrained(outdir)
        tokenizer.save_pretrained(outdir)
        mlflow.log_artifacts(outdir, artifact_path="model")
        print("Saved model to", outdir)

if __name__ == "__main__":
    main()
