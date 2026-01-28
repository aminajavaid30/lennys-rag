import axios from 'axios';

// Configure axios instance
const api = axios.create({
  baseURL: 'http://localhost:8000/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// API service for backend calls
export const ragAPI = {
  // Single query endpoint
  async query(queryText) {
    try {
      const response = await api.post('/query', {
        query: queryText,
      });
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  // Interactive/conversation endpoints
  async startSession() {
    try {
      const response = await api.post('/session/start');
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  async querySession(sessionId, queryText) {
    try {
      const response = await api.post(`/session/${sessionId}/query`, {
        query: queryText,
      });
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  async getSessionHistory(sessionId) {
    try {
      const response = await api.get(`/session/${sessionId}/history`);
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  async endSession(sessionId) {
    try {
      const response = await api.post(`/session/${sessionId}/end`);
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  // List available interviews
  async listInterviews() {
    try {
      const response = await api.get('/interviews');
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  // Get interviews status (available vs ingested)
  async getInterviewsStatus() {
    try {
      const response = await api.get('/interviews/status');
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  // Get embeddings count (for status checking)
  async getEmbeddingsCount() {
    try {
      const response = await api.get('/status');
      return response.data;
    } catch (error) {
      throw this._handleError(error);
    }
  },

  // Error handling
  _handleError(error) {
    if (error.response) {
      // Server responded with error
      return new Error(error.response.data?.message || 'Server error');
    } else if (error.request) {
      // Request made but no response
      return new Error('No response from server. Make sure backend is running on http://localhost:8000');
    } else {
      return new Error('Error making request: ' + error.message);
    }
  },
};

export default api;
