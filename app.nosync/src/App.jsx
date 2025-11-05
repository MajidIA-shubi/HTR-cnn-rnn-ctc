import { useState } from 'react';
import './App.css';
import axios from 'axios';

function App() {
  const [transcription, setTranscription] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [myFile, setFile] = useState('');
  const [processingError, setProcessingError] = useState('');
  const [imagePreviewUrl, setImagePreviewUrl] = useState('');

  const handleFileUpload = async (file) => {
    setIsProcessing(true);
    setFile(file);
    setProcessingError('');
    setTranscription('');
  
    // Generate local preview URL
    const previewUrl = URL.createObjectURL(file);
    setImagePreviewUrl(previewUrl);
  
    try {
      const formData = new FormData();
      formData.append('image', file);
  
      const response = await axios.post('http://127.0.0.1:5000/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data'
        }
      });
  
      if (response.data) {
        console.log(response.data);
        setTranscription(response.data.prediction || "No text detected in image.");
      }
    } catch (error) {
      console.error('Erreur:', error);
      setTranscription("Erreur lors du traitement");
      setProcessingError("Erreur de communication avec le serveur");
    } finally {
      setIsProcessing(false);
    }
  };
  

  return (
    <div className="d-flex flex-column min-vh-100">
      <Navbar />

      <main className="flex-grow-1">
        <div className="container-fluid">
          <div className="row g-0">
            <div className="col-md-12 p-4">
              <div className="h-100 p-4 bg-white rounded-4 shadow-sm">
                <h3 className="mb-4 text-purple">Handwritten Image</h3>

                <FileUpload 
                  onUpload={handleFileUpload}
                  isProcessing={isProcessing}
                />
{imagePreviewUrl && (
  <div className="mt-3 text-center">
    <img 
      src={imagePreviewUrl} 
      alt="Preview" 
      className="img-fluid rounded shadow-sm" 
      style={{ maxHeight: '300px', objectFit: 'contain' }}
    />
  </div>
)}

                {processingError && (
                  <div className="alert alert-warning mt-3">
                    <i className="bi bi-exclamation-triangle-fill me-2"></i>
                    {processingError}
                  </div>
                )}

                <textarea
                  className="form-control translation-box mt-3"
                  value={transcription}
                  readOnly
                  placeholder="Detected text will appear here..."
                />
              </div>
            </div>
          </div>
        </div>
      </main>

      <Footer />
    </div>
  );
}


const Navbar = () => (
  <nav className="navbar navbar-expand-lg navbar-dark bg-purple shadow-sm">
    <div className="container">
      <a className="navbar-brand d-flex align-items-center" href="#">
        <i className="bi bi-pencil-square fs-3 me-2"></i>
        HandwriteScan AI
      </a>
      <button className="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
        <span className="navbar-toggler-icon"></span>
      </button>
    </div>
  </nav>
);

const Footer = () => (
  <footer className="bg-purple text-white mt-auto">
    <div className="container py-4">
      <div className="row g-4">
        <div className="col-md-6 text-center text-md-start">
          <h5>HandwriteScan AI</h5>
          <p className="mb-0 small">Recognize handwritten text using CNN+BiLSTM+CTC</p>
        </div>
        <div className="col-md-6">
          <div className="d-flex justify-content-md-end justify-content-center gap-4">
            <a href="#" className="text-white text-decoration-none small">Privacy Policy</a>
            <a href="#" className="text-white text-decoration-none small">Terms of Service</a>
            <a href="#" className="text-white text-decoration-none small">Contact Us</a>
          </div>
        </div>
      </div>
    </div>
  </footer>
);

const FileUpload = ({ onUpload, isProcessing }) => {
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) onUpload(file);
  };

  return (
    <div className={`upload-box p-5 text-center rounded-3 ${isProcessing ? 'processing' : ''}`}>
      <input
        type="file"
        id="image-upload"
        className="d-none"
        accept="image/*"
        onChange={handleFileChange}
        disabled={isProcessing}
      />
      <label 
        htmlFor="image-upload" 
        className="d-flex flex-column align-items-center cursor-pointer"
      >
        {isProcessing ? (
          <div className="spinner-border text-purple" role="status">
            <span className="visually-hidden">Loading...</span>
          </div>
        ) : (
          <>
            <div className="upload-icon bg-purple text-white rounded-circle mb-3">
              <i className="bi bi-file-earmark-image fs-2"></i>
            </div>
            <h5 className="text-dark mb-1">Drop image file here</h5>
            <small className="text-muted">or click to upload (JPG, PNG...)</small>
          </>
        )}
      </label>
    </div>
  );
};

export default App;
