# AI Misinformation Detector

## Overview
This project implements a machine learning pipeline to detect fake political news articles using classical NLP techniques.

## Dataset
ISOT Fake News Dataset (Kaggle)

## Models Compared
- Logistic Regression
- Linear SVM
- Random Forest

## Results
Best Model: Random Forest  
Accuracy: ~99%  
F1 Score: ~0.996

## Features
- Text preprocessing
- TF-IDF vectorization
- Model comparison pipeline
- Automatic best model selection
- Real-time prediction script

## Limitations
Model performance decreases when evaluated on out-of-domain news topics due to vocabulary and domain bias.
