# INTERNSHIP TASK -4: Machine Learning Model Implementation

## 🎯 Objective
Create a predictive model using Scikit-Learn to classify or predict outcomes from a dataset (spam email detection).

## 📋 Project Overview
This project implements a **Spam Email Detection System** using machine learning algorithms. The system can classify emails as either spam or legitimate (ham) with high accuracy.

## 🚀 Features
- **Multiple ML Models**: Naive Bayes, Logistic Regression, and SVM
- **Text Vectorization**: TF-IDF feature extraction
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score
- **Visualizations**: Performance charts and confusion matrices
- **Real-time Testing**: Test with custom email examples

## 📁 Project Structure
```
spam_detection_ml/
├── spam_detection_model.ipynb    # Jupyter Notebook with detailed implementation
├── spam_detection.py              # Standalone Python script
├── README.md                      # This file
└── Output files (generated):
    ├── class_distribution.png     # Dataset distribution visualization
    ├── model_performance.png      # Model comparison charts
    └── confusion_matrix.png       # Confusion matrix heatmap
```

## 🛠️ Requirements
Install the required packages:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## 📊 Usage

### Option 1: Run Jupyter Notebook (Recommended)
```bash
jupyter notebook spam_detection_model.ipynb
```
Then run all cells to see the complete implementation with detailed explanations.

### Option 2: Run Python Script
```bash
python spam_detection.py
```
This will execute the entire pipeline and generate visualizations.

## 🔍 What the Model Does

1. **Data Loading**: Creates a sample dataset with 50 emails (20 spam, 30 ham)
2. **Preprocessing**: Converts text to numerical features using TF-IDF
3. **Model Training**: Trains three different ML models
4. **Evaluation**: Compares models using multiple metrics
5. **Visualization**: Generates performance charts
6. **Testing**: Tests the best model with new email examples

## 📈 Model Performance

The system trains and compares three models:
- **Naive Bayes**: Fast and effective for text classification
- **Logistic Regression**: Linear model with good interpretability
- **Support Vector Machine**: Powerful for high-dimensional data

Each model is evaluated using:
- ✅ **Accuracy**: Overall correctness
- ✅ **Precision**: Spam detection accuracy
- ✅ **Recall**: Spam detection coverage
- ✅ **F1-Score**: Balanced performance metric

## 🎨 Output Visualizations

The project generates three visualization files:

1. **class_distribution.png**: Shows the balance between spam and ham emails
2. **model_performance.png**: Compares all models across all metrics
3. **confusion_matrix.png**: Shows prediction accuracy breakdown

## 🧪 Testing with New Emails

The model can classify new emails. Example predictions:

| Email | Prediction |
|-------|------------|
| "Congratulations! You won a free iPhone..." | 🚫 SPAM |
| "Hi, let's meet for coffee tomorrow..." | ✅ HAM |
| "URGENT: Your bank account needs verification..." | 🚫 SPAM |
| "The meeting has been rescheduled..." | ✅ HAM |

## 🔧 Customization

To use your own dataset:
1. Replace the `create_dataset()` function with your data loading code
2. Ensure your data has 'email' and 'label' columns
3. Run the script to train on your custom data

## 📚 Learning Outcomes

This project demonstrates:
- ✅ Text preprocessing and feature extraction
- ✅ Training multiple ML models
- ✅ Model evaluation and comparison
- ✅ Data visualization with matplotlib/seaborn
- ✅ Practical application of Scikit-Learn

## 🎓 CODTECH Internship
**Task**: Machine Learning Model Implementation  
**Deliverable**: Jupyter Notebook showcasing model implementation and evaluation  
**Status**: ✅ Completed

## 📝 Notes

- The sample dataset is for demonstration purposes
- For production use, train on larger datasets (e.g., SMS Spam Collection, Enron Email Dataset)
- Consider implementing cross-validation for more robust evaluation
- The model can be easily extended with additional features

## 🚀 Next Steps

To improve the model:
1. Use a larger, real-world dataset
2. Implement advanced text preprocessing (stemming, lemmatization)
3. Try deep learning models (LSTM, BERT)
4. Add cross-validation
5. Deploy as a web service or API

---

**Author**: CODTECH Intern  
**Date**: February 2, 2026  
**Framework**: Scikit-Learn  
**Language**: Python 3.x
