import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


def load_image(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def kmeans_scratch(pixels, clusters, max_iter, tol, random_state):
    if pixels.shape[0] < clusters:
        raise ValueError("Number of clusters exceeds number of pixels")

    np.random.seed(random_state)
    pick = np.random.choice(pixels.shape[0], clusters, replace=False)
    centers = pixels[pick].astype(float)
    labels = np.zeros(pixels.shape[0], dtype=int)

    for _ in range(max_iter):
        # Assign pixels to the closest center.
        dists = np.zeros((pixels.shape[0], clusters), dtype=float)
        for k in range(clusters):
            diff = pixels - centers[k]
            dists[:, k] = np.sum(diff * diff, axis=1)
        new_labels = np.argmin(dists, axis=1)

        # Update centers.
        new_centers = centers.copy()
        for k in range(clusters):
            mask = new_labels == k
            if np.any(mask):
                new_centers[k] = pixels[mask].mean(axis=0)
            else:
                # Empty cluster -> random pixel.
                new_centers[k] = pixels[np.random.randint(0, pixels.shape[0])]

        move = np.max(np.linalg.norm(new_centers - centers, axis=1))
        centers = new_centers
        labels = new_labels

        if move <= tol:
            break

    return centers, labels

# Segmentation function that uses either sklearn's KMeans or a scratch implementation
def segment_image(image, clusters, random_state, method, max_iter, tol):
    h, w, c = image.shape
    pixels = image.reshape(-1, c).astype(float)

    if method == "sklearn":
        model = KMeans(
            n_clusters=clusters,
            n_init=10,
            random_state=random_state,
            max_iter=max_iter,
            tol=tol,
        )
        labels = model.fit_predict(pixels)
        centers = model.cluster_centers_
    else:
        centers, labels = kmeans_scratch(pixels, clusters, max_iter, tol, random_state)

    segmented = centers[labels].reshape(h, w, c)
    return np.clip(segmented, 0, 255).astype(np.uint8)


def save_image(array, path):
    Image.fromarray(array).save(path)


def iter_images(input_path):
    if input_path.is_file():
        return [input_path]
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(sorted(input_path.glob(ext)))
    return images

# Used GPT for help with this main script for running the KMeans segmentation
def main():
    parser = argparse.ArgumentParser(description="KMeans image segmentation")
    parser.add_argument("--input", required=True, help="Image file or directory")
    parser.add_argument("--clusters", type=int, default=5, help="Number of KMeans clusters")
    parser.add_argument("--output", default="./segmented", help="Output directory")
    parser.add_argument(
        "--method",
        choices=["sklearn", "scratch"],
        default="sklearn",
        help="Clustering implementation",
    )
    parser.add_argument("--max-iter", type=int, default=50, help="Maximum KMeans iterations")
    parser.add_argument("--tol", type=float, default=1e-4, help="Convergence tolerance")
    parser.add_argument("--random-state", type=int, default=42, help="KMeans random state")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = iter_images(input_path)
    if not images:
        raise FileNotFoundError(f"No images found at: {input_path}")

    for image_path in images:
        image = load_image(image_path)
        segmented = segment_image(
            image,
            args.clusters,
            args.random_state,
            args.method,
            args.max_iter,
            args.tol,
        )

        output_path = output_dir / (
            f"{image_path.stem}_{args.method}_kmeans{args.clusters}{image_path.suffix}"
        )
        save_image(segmented, output_path)
        print(f"Saved: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
