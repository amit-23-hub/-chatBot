import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import json

class RAGSystem:
    def __init__(self, collection_name: str = "ml_interview_kb"):
        self.collection_name = collection_name
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = None
        self.collection = None
        self.initialized = False
    
    def initialize(self):
        """Initialize ChromaDB and load documents"""
        try:
            # Initialize ChromaDB client with new API
            self.client = chromadb.PersistentClient(path="./chroma_db")
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            # Load sample documents if collection is empty
            if self.collection.count() == 0:
                self._load_sample_documents()
            
            self.initialized = True
            print(f"RAG system initialized with {self.collection.count()} documents")
            
        except Exception as e:
            print(f"Error initializing RAG system: {e}")
            raise
    
    def _load_sample_documents(self):
        """Load sample ML interview documents"""
        documents = [
            {
                "content": """
                Machine Learning Basics:
                Machine Learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. There are three main types:
                1. Supervised Learning: Uses labeled data to train models (e.g., classification, regression)
                2. Unsupervised Learning: Finds patterns in unlabeled data (e.g., clustering, dimensionality reduction)
                3. Reinforcement Learning: Learns through interaction with an environment using rewards and penalties
                """,
                "source": "ML Fundamentals",
                "metadata": {"topic": "basics", "type": "theory"}
            },
            {
                "content": """
                Common ML Algorithms:
                1. Linear Regression: Predicts continuous values using a linear relationship
                2. Logistic Regression: Binary classification using sigmoid function
                3. Decision Trees: Tree-like model for classification and regression
                4. Random Forest: Ensemble of decision trees for better accuracy
                5. Support Vector Machines (SVM): Finds optimal hyperplane for classification
                6. K-Means Clustering: Unsupervised clustering algorithm
                7. Neural Networks: Multi-layer perceptrons for complex pattern recognition
                """,
                "source": "ML Algorithms",
                "metadata": {"topic": "algorithms", "type": "theory"}
            },
            {
                "content": """
                Overfitting and Underfitting:
                Overfitting occurs when a model learns the training data too well, including noise, leading to poor generalization. Signs: High training accuracy, low validation accuracy.
                Underfitting occurs when a model is too simple to capture underlying patterns. Signs: Low training and validation accuracy.
                Solutions for overfitting: Cross-validation, regularization (L1/L2), dropout, early stopping, more data.
                Solutions for underfitting: Increase model complexity, reduce regularization, feature engineering, longer training.
                """,
                "source": "Model Training",
                "metadata": {"topic": "training", "type": "theory"}
            },
            {
                "content": """
                Evaluation Metrics:
                Classification: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
                Regression: MSE, RMSE, MAE, R-squared
                Precision = TP / (TP + FP) - measures false positives
                Recall = TP / (TP + FN) - measures false negatives
                F1-Score = 2 * (Precision * Recall) / (Precision + Recall) - harmonic mean
                """,
                "source": "Evaluation Metrics",
                "metadata": {"topic": "evaluation", "type": "theory"}
            },
            {
                "content": """
                Gradient Descent:
                Gradient Descent is an optimization algorithm used to minimize the cost function. Types:
                1. Batch Gradient Descent: Uses entire dataset for each update
                2. Stochastic Gradient Descent (SGD): Uses one sample per update
                3. Mini-batch Gradient Descent: Uses small batches (most common)
                Learning rate controls step size. Too high: may overshoot minimum. Too low: slow convergence.
                """,
                "source": "Optimization",
                "metadata": {"topic": "optimization", "type": "theory"}
            },
            {
                "content": """
                Deep Learning Concepts:
                Neural Networks consist of layers: Input layer, Hidden layers, Output layer.
                Activation functions: ReLU (most common), Sigmoid, Tanh, Softmax (for multi-class)
                Backpropagation: Algorithm to compute gradients and update weights
                Common architectures: CNN (for images), RNN/LSTM (for sequences), Transformer (for NLP)
                """,
                "source": "Deep Learning",
                "metadata": {"topic": "deep_learning", "type": "theory"}
            },
            {
                "content": """
                Feature Engineering:
                Important techniques: One-hot encoding, Label encoding, Feature scaling (Standardization/Normalization), 
                Handling missing values (mean/median/mode imputation), Feature selection, Dimensionality reduction (PCA)
                Categorical variables need encoding. Numerical features often need scaling for distance-based algorithms.
                """,
                "source": "Feature Engineering",
                "metadata": {"topic": "preprocessing", "type": "practice"}
            },
            {
                "content": """
                Interview Coding Problem Example - Binary Classification:
                Problem: Implement logistic regression from scratch using gradient descent.
                Key points: Initialize weights, define sigmoid function, implement cost function, 
                gradient computation, update weights iteratively, predict function.
                Time complexity: O(n*m*iterations) where n=samples, m=features
                """,
                "source": "Coding Problems",
                "metadata": {"topic": "coding", "type": "practice"}
            },
            {
                "content": """
                Bias-Variance Tradeoff:
                Bias: Error from overly simplistic assumptions (underfitting)
                Variance: Error from sensitivity to small fluctuations (overfitting)
                Total Error = Bias² + Variance + Irreducible Error
                Goal: Find balance between bias and variance for optimal model performance
                """,
                "source": "Model Theory",
                "metadata": {"topic": "theory", "type": "concept"}
            },
            {
                "content": """
                Cross-Validation:
                K-fold cross-validation splits data into k folds, trains on k-1 folds, tests on 1 fold, repeats k times.
                Stratified K-fold maintains class distribution in each fold (important for imbalanced data).
                Leave-one-out: k = n (number of samples), very computationally expensive.
                Helps assess model generalization and reduce overfitting risk.
                """,
                "source": "Validation Techniques",
                "metadata": {"topic": "validation", "type": "practice"}
            }
        ]
        
        # Add documents to ChromaDB
        contents = [doc["content"] for doc in documents]
        embeddings = self.embedding_model.encode(contents).tolist()
        ids = [f"doc_{i}" for i in range(len(documents))]
        metadatas = [
            {
                "source": doc["source"],
                **doc["metadata"]
            }
            for doc in documents
        ]
        
        self.collection.add(
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas,
            ids=ids
        )
    
    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve relevant context for a query
        """
        if not self.initialized:
            try:
                self.initialize()
            except Exception as e:
                print(f"Warning: RAG initialization failed: {e}")
                # Return empty context if initialization fails
                return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query).tolist()
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            # Format results
            retrieved_docs = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    retrieved_docs.append({
                        "content": results['documents'][0][i],
                        "source": results['metadatas'][0][i].get('source', 'Unknown'),
                        "metadata": results['metadatas'][0][i]
                    })
            
            return retrieved_docs
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return []

