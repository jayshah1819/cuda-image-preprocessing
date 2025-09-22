This project is focused on practicing custom CUDA kernels for image preprocessing.

What This Code Does:

In this , I handle the following tasks step by step:

Load raw image data: We start with images in the standard uint8 format (0–255 per color channel). These could come from a camera, a video, or just image files.

Resize with bilinear interpolation: Real-world images often have different resolutions than what a model expects. 
-- We resize each image to a fixed width and height using bilinear interpolation, which estimates pixel values at non-integer positions by averaging the values of nearby pixels. This produces smoother images than simple nearest-neighbor resizing.

Convert color channels (BGR → RGB): Many models expect images in RGB format, but some image sources use BGR. We optionally swap channels on the GPU for speed.

Normalize pixel values: Neural networks perform better when input values are scaled and normalized. We scale each pixel by a factor (e.g., dividing by 255) and optionally subtract the mean and divide by the standard deviation for each channel.

Pack into GPU tensor: After all preprocessing, we organize the image data in memory as a contiguous tensor in GPU memory. This structure allows deep learning frameworks to access the data efficiently during inference.# cuda-image-preprocessing
