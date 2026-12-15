import os
import pandas as pd
import numpy as np
import tensorflow as tf
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import autokeras as ak
import matplotlib.pyplot as plt

# Quiet tensorflow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

#configuration for the model
config = {
    'model_type': 'conventional',  # Options: 'conventional' or 'nas'
    'conventional': {
        'epochs': 10,
        'input_shape': (None,),  # To be updated after loading data
        'layer_units': [128, 64, 32],  # Units in each layer
        'activations': ['relu', 'relu', 'relu'],  # Activation functions for each layer
        'output_units': 1,  # For binary classification
        'output_activation': 'sigmoid',  # 'sigmoid' for binary, 'softmax' for multi-class
        'dropout_rates': [0.5, 0.5],  # Dropout rates for each dropout layer
        'optimizer': 'adam',
        'loss_function': 'binary_crossentropy',
        'metrics': ['accuracy']
    },
    'nas': {
        'max_trials': 10,  # The number of different architectures to try
        'epochs': 10,      # Number of epochs for training each model
        'objective': 'val_accuracy'  # Objective to optimize for during search
    }
}


# Load and preprocess data
def load_preprocess_data():
    # Load ARFF files
    train_data, _ = arff.loadarff('KDDTrain+.ARFF')
    test_data, _ = arff.loadarff('KDDTest+.ARFF')

    # Convert to Pandas DataFrame
    df_train = pd.DataFrame(train_data)
    df_test = pd.DataFrame(test_data)

    # Binary labels (1 for attack, 0 for normal)
    y_train = (df_train['label'] != b'normal').astype(int)
    y_test = (df_test['label'] != b'normal').astype(int)

    # Drop the label column from features
    X_train = df_train.drop(['label'], axis=1)
    X_test = df_test.drop(['label'], axis=1)

    # Handling categorical variables
    categorical_features = ['protocol_type', 'service', 'flag']
    transformer = ColumnTransformer(transformers=[('cat', OneHotEncoder(), categorical_features)], remainder='passthrough')
    
    X_train = transformer.fit_transform(X_train)
    X_test = transformer.transform(X_test)

    # Normalization
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    config['input_shape'] = (X_train.shape[1],)

    return {'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test}

# Build conventional DRL model
def build_drl_model(config):
    conv_config = config['conventional']
    model = Sequential()
    for i, units in enumerate(conv_config['layer_units']):
        model.add(Dense(units=units, activation=conv_config['activations'][i]))
        if i < len(conv_config['dropout_rates']):
            model.add(Dropout(conv_config['dropout_rates'][i]))

    model.add(Dense(units=conv_config['output_units'], activation=conv_config['output_activation']))
    model.compile(optimizer=conv_config['optimizer'], loss=conv_config['loss_function'], metrics=conv_config['metrics'])
    return model

# Build NAS model
def nas_modeling(X_train, y_train, X_test, y_test, config):
    nas_config = config['nas']
    model = ak.StructuredDataClassifier(max_trials=nas_config['max_trials'], objective=nas_config['objective'], overwrite=True)

    # Fit the model and get history
    history = model.fit(X_train, y_train, epochs=nas_config['epochs'])

    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test)
    print("NAS model test accuracy: %.3f" % accuracy)

    best_model = model.export_model()
    best_model.save('best_nas_model', save_format='tf')

    return best_model, history, accuracy

# Evaluate model performance
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1_score': f1}

# Plot metrics
def plot_metrics(history):
    plt.figure(figsize=(12, 4))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')

    plt.show()

# Report performance
def report_performance(evaluation_metrics):
    print("Performance Report:")
    print(f"Accuracy: {evaluation_metrics['accuracy']}")
    print(f"Precision: {evaluation_metrics['precision']}")
    print(f"Recall: {evaluation_metrics['recall']}")
    print(f"F1-Score: {evaluation_metrics['f1_score']}")

def main():
    # Load and preprocess data
    data = load_preprocess_data()

    # Choose between conventional model and NAS model based on config
    if config['model_type'] == 'conventional':
        # Use the conventional DRL model
        model = build_drl_model(config)
        history = model.fit(data['X_train'], data['y_train'], epochs=config['epochs'], validation_data=(data['X_test'], data['y_test']))
        evaluation_metrics = evaluate_model(model, data['X_test'], data['y_test'])
        plot_metrics(history)
        report_performance(evaluation_metrics)
    elif config['model_type'] == 'nas':
        # Use NAS for model optimization
        best_model, history, accuracy = nas_modeling(data['X_train'], data['y_train'], data['X_test'], data['y_test'], config)
        plot_metrics(history)
        print("NAS Model Test Accuracy: %.3f" % accuracy)
        # Additional NAS reporting can be added here
    else:
        print("Invalid model type specified in config.")

if __name__ == "__main__":
    main()

