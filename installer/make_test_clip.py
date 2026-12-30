"""Turn one image into a short video with slow panning, as input for the package self-test: IMAGE OUTPUT.mp4"""
import sys

import cv2

image = cv2.imread(sys.argv[1])
height, width = image.shape[0] // 2 * 2 - 40, image.shape[1] // 2 * 2 - 40
writer = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height))
if not writer.isOpened():
    raise SystemExit("Could not create the test video")
for step in range(20):
    writer.write(image[step:step + height, step:step + width])
writer.release()
