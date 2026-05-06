# ======================
# IMPORTS
# ======================
import os
from ultralytics import YOLO


# ======================
# CONFIG
# ======================
DATA_YAML = "data.yaml"
MODEL_PATH = "runs/detect/train2/weights/best.pt"

# ======================
# CHECK DATASET
# ======================
def check_dataset(base_path="car_dataset-master"):
    print("\n[STEP 1] Checking dataset structure...\n")

    for split in ["train", "valid", "test"]:
        image_path = os.path.join(base_path, split, "images")
        label_path = os.path.join(base_path, split, "labels")

        num_images = len(os.listdir(image_path))
        num_labels = len(os.listdir(label_path))

        print(f"{split.upper()}:")
        print(f" - Images: {num_images}")
        print(f" - Labels: {num_labels}\n")

    print("✅ Dataset check complete\n")


# ======================
# TRAIN MODEL
# ======================
def train_model(epochs=5, imgsz=320, batch=4):
    print("\n🚀 YOLO Training Started\n")

    print("[STEP 2] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")  # lightweight model

    print("[STEP 3] Training model...")
    model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch
    )

    print("\n✅ Training Completed!\n")


# ======================
# LOAD TRAINED MODEL
# ======================
def load_model():
    print("[STEP 4] Loading trained model...")

    base_path = "runs/detect"
    if not os.path.exists(base_path):
        print("❌ No training runs found!")
        return None

    runs = os.listdir(base_path)
    runs = [r for r in runs if r.startswith("train")]

    if not runs:
        print("❌ No trained model found!")
        return None

    # Get latest run (train, train2, train3...)
    latest_run = sorted(runs, key=lambda x: int(x.replace("train", "") or 1))[-1]

    model_path = os.path.join(base_path, latest_run, "weights", "best.pt")

    if not os.path.exists(model_path):
        print("❌ Model file not found inside latest run!")
        return None

    print(f"[INFO] Loading model from: {model_path}")

    model = YOLO(model_path)
    print("✅ Model loaded successfully\n")

    return model

# ======================
# PREDICT SINGLE IMAGE
# ======================
def predict_image(model, image_path):
    print(f"[STEP 5] Predicting image: {image_path}")

    if not os.path.exists(image_path):
        print("❌ Image not found!")
        return

    results = model.predict(
        source=image_path,
        show=True,
        save=True
    )

    print("✅ Prediction done!\n")
    return results


# ======================
# PREDICT MULTIPLE IMAGES
# ======================
def predict_folder(model, folder_path):
    print(f"[STEP 6] Predicting all images in: {folder_path}\n")

    for img in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img)
        predict_image(model, img_path)


# ======================
# MAIN PIPELINE
# ======================
def main():
    print("\n🚗 YOLO Car Detection Pipeline\n")

    # Step 1: Check dataset
    check_dataset()

    # 🔥 Ask whether to train
    choice = input("Do you want to train the model? (y/n): ").lower()

    if choice == "y":
        train_model(epochs=3, imgsz=320, batch=2)
    else:
        print("[INFO] Skipping training...")

    # Step 2: Load trained model
    model = load_model()
    if model is None:
        return

    # Step 3: Predict
    predict_image(model, "post_test_set/road.jpg")

    print("🎉 Done!\n")



# ======================
# ENTRY POINT
# ======================
if __name__ == "__main__":
    main()