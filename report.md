## Method 1: scikit-learn KMeans
- Reshape the image to `(H*W, 3)` so each row is one pixel.
- Fit `sklearn.cluster.KMeans` on those pixels.
- Use the cluster centers to rebuild the image.

Important parameters:
- `n_clusters`: number of color groups.
- `max_iter`: how long K-means can run.
- `tol`: how small the center change has to be to stop.
- `random_state`: keeps the random start the same.

## Method 2: K-means from Scratch
Steps I used:
1) Pick `K` random pixels as the starting centers.
2) Assign each pixel to the closest center (squared distance).
3) Update centers by averaging the pixels in each cluster.
4) If a cluster is empty, pick a random pixel for that center.
5) Stop if the biggest center move is below `tol` or if we hit `max_iter`.

This is basically the standard K-means loop but written directly with NumPy.

## How to Run

```bash
# scikit-learn version
python segment_kmeans.py --input . --clusters 5 --output segmented --method sklearn --max-iter 50 --tol 1e-4

# scratch version
python segment_kmeans.py --input . --clusters 5 --output segmented --method scratch --max-iter 50 --tol 1e-4
```

## Results
- The images are color-quantized to K=5 main colors.
- The sklearn and scratch versions look pretty similar for the same K.
- The scratch version can stop at a different iteration because it starts randomly.


