# Filter Images Using Modern Face Recognition
## How does it work?
There are mainly following steps involved:
1. Detect face in an image.
2. Align face.
3. Generate 128-dimensional embedding of face.
4. Train KNN or SVM using face embeddings.

## Face Detection
Given an image, extract the bounding boxes of faces in the image. For face detection, pretrained deep learning model MTCNN is used. The tensorflow implementation by ipazc: https://github.com/ipazc/mtcnn.
## Face Alignment
Face is centered and eyes lie on a horizontal line. For face alignment, Dlib's facial landmark based implementation with OpenCV's affine transformation in imutils is used. [face aligner](https://github.com/jrosebr1/imutils/blob/master/imutils/face_utils/facealigner.py). Running the `test_face_recognition.py` also shows faces before and after alignment. Try running:
```sh
test_face_recognition.py -i test_image.jpg
```
## Generate Face Embedding
Face embedding is generated using pretrained [Openface](https://cmusatyalab.github.io/openface/) [torch](http://torch.ch/) model. It uses a deep neural network to represent (or embed) the face on a 128-dimensional unit hypersphere. The embedding is a generic representation for anybody's face. Unlike other face representations, this embedding has the nice property that a larger distance between two face embeddings means that the faces are likely not of the same person. [Openface] is based on the CVPR 2015 paper [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://www.cv-foundation.org/openaccess/content_cvpr_2015/app/1A_089.pdf) by Florian Schroff, Dmitry Kalenichenko, and James Philbin at Google.