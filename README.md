1. Project Overview
--Stylelens is a deep learning based visual product search application for an Online fashion shop.
--The application allows users to upload an image of clothing item and find visually similar products from a fashion catalogue.
--Instead of searching using text or product names, users can search using images.

2. Project Objectives
--Develop an image based fashion product search system.
--Use deep learning to extract the image.
--Find visually similar products using image embeddings.
--Evaluate the performance of the visual search system.

3. Deep Learning Model
-- The main model used in this project is CLIP Vit B/32.
--CLIP stands for Contrsative Language Image Pretraining.
-- the project uses fine tuned CLIP image encoder with the triplet margin loss.

4. Working
--The user uploads a clothing image.
--The CLIP model converts the image into a numerical embeddings.
--The application compares this embedding with product embeddings stored in the catalogue.
--Cosine similarity is used to identify visually similar products.
--The most similar products are displayed to the user.

5. Used Versions
--python
--pytorch
--CLIP Vit B/32
--numpy/pandas/pillow
--Kagglehub (Database)
--HTML and CSS (Frontend)
--Git and Github

6. Testing and evaluation
-- The application was tested using the different clothing images, including unseen images.
--Checking the displayed similar products and similarity scores.
--Testing the application with unseen images and measuring CPU prediction time.

GITHUB REPOSITORY LINK:
    https://github.com/patel0111/StyleLens

DOWNLOADING MODEL AND DATASET
1. Download fashion_app_data.zip from release.
2. Extract the zip file.
3. Place the fashion_app_data folder inside the Stylelens application directory.
4. while running the project upload the Stylelens_v3.zip file to the goole colab. (NOTE: Do not extract Stylelens_v3.zip just need to upload the file to colab)
