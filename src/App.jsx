import React, { useState, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs';

function App() {
  const [model, setModel] = useState(null);
  const [image, setImage] = useState(null);
  const [prediction, setPrediction] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Load model on mount
  useEffect(() => {
    const loadModel = async () => {
      setLoading(true);
      setError(null);
      try {
        // Clear any existing models
        if (model) {
          model.dispose();
        }

        // Load model with explicit error handling
        const loadedModel = await tf.loadLayersModel('/makeup_model_tfjs/model.json');
        
        // Verify model has proper input shape
        if (!loadedModel.inputs[0].shape) {
          throw new Error('Model is missing input shape configuration');
        }
        
        console.log('✅ Model loaded successfully. Input shape:', loadedModel.inputs[0].shape);
        setModel(loadedModel);
      } catch (err) {
        console.error('❌ Failed to load model:', err);
        setError(`Failed to load model: ${err.message}`);
      } finally {
        setLoading(false);
      }
    };

    loadModel();

    // Cleanup function
    return () => {
      if (model) {
        model.dispose();
      }
    };
  }, []);

  // Handle file input
  const handleImageUpload = (event) => {
    const file = event.target.files[0];
    if (file) {
      const imageURL = URL.createObjectURL(file);
      setImage(imageURL);
      setPrediction(''); // Clear previous prediction
    }
  };

  // Run prediction
  const predict = async () => {
    if (!model || !image) return;

    setLoading(true);
    setError(null);

    try {
      const img = new Image();
      img.src = image;
      img.crossOrigin = 'anonymous';

      await new Promise((resolve) => {
        img.onload = resolve;
      });

      // Get model's expected input shape (excluding batch dimension)
      const inputShape = model.inputs[0].shape.slice(1);
      const [height, width, channels] = inputShape;

      // Preprocess image to match model requirements
      const tensor = tf.tidy(() => {
        return tf.browser.fromPixels(img)
          .resizeNearestNeighbor([height, width])
          .toFloat()
          .div(tf.scalar(255.0)) // Normalize if your model expects [0,1]
          .expandDims();
      });

      const predictionTensor = model.predict(tensor);
      const predictionArray = await predictionTensor.array();
      predictionTensor.dispose();

      const labels = ['No Makeup', 'Makeup']; // Change if your labels differ
      const predictedIndex = predictionArray[0].indexOf(Math.max(...predictionArray[0]));
      setPrediction(labels[predictedIndex]);
    } catch (err) {
      console.error('Prediction error:', err);
      setError(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: '2rem', fontFamily: 'Arial', maxWidth: '600px', margin: '0 auto' }}>
      <h2 style={{ color: '#ff6b81' }}>💄 Makeup Style Classifier</h2>

      {loading && <p>Loading...</p>}
      {error && <p style={{ color: 'red' }}>{error}</p>}

      <input 
        type="file" 
        accept="image/*" 
        onChange={handleImageUpload}
        disabled={loading || !model}
        style={{ padding: '8px' }}
      />
      <br /><br />

      {image && (
        <>
          <img 
            src={image} 
            alt="Uploaded preview" 
            style={{ border: '1px solid #ddd', borderRadius: '4px' }}
          />
          <br /><br />
          <button 
            onClick={predict} 
            disabled={loading}
            style={{
              padding: '8px 16px',
              background: '#ff6b81',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer'
            }}
          >
            {loading ? 'Processing...' : 'Predict'}
          </button>
        </>
      )}

      {prediction && (
        <h3 style={{ marginTop: '20px' }}>
          🧠 Prediction: <span style={{ color: '#ff6b81' }}>{prediction}</span>
        </h3>
      )}

      {model && (
        <div style={{ marginTop: '20px', fontSize: '0.8em', color: '#666' }}>
          Model loaded. Input shape: [{model.inputs[0].shape.slice(1).join(', ')}]
        </div>
      )}
    </div>
  );
}

export default App;