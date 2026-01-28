import React, { useState } from 'react';
import { ragAPI } from '../services/ragAPI';
import './QueryInterface.css';
import ResponseDisplay from './ResponseDisplay';

export default function QueryInterface({ embeddingsCount }) {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleQuery = async (e) => {
    e.preventDefault();

    if (!query.trim()) {
      setError('Please enter a question');
      return;
    }

    if (embeddingsCount === 0) {
      setError('No embeddings loaded. Please run ingestion on the backend first.');
      return;
    }

    setLoading(true);
    setError(null);
    setResponse(null);

    try {
      const result = await ragAPI.query(query);
      setResponse(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setQuery('');
    setResponse(null);
    setError(null);
  };

  const handleExampleQuestion = (question) => {
    setQuery(question);
  };

  return (
    <div className="query-interface">
      <div className="query-header">
        <h2>Search the Wisdom</h2>
        <p>Ask anything about product, growth & leadership from Lenny's Podcast interviews</p>
      </div>

      <form className="query-form" onSubmit={handleQuery}>
        <div className="input-container">
          <input
            type="text"
            placeholder="Ask anything about product, growth, leadership..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={loading || embeddingsCount === 0}
            className="query-input"
          />
          <button
            type="submit"
            disabled={loading || embeddingsCount === 0}
            className="search-button"
          >
            {loading ? '🔄 Searching...' : '🔍'}
          </button>
        </div>

        {response && (
          <button type="button" className="clear-button" onClick={handleClear}>
            Clear
          </button>
        )}
      </form>

      {error && (
        <div className="error-message">
          <span>⚠️ {error}</span>
        </div>
      )}

      {response && <ResponseDisplay response={response} />}

      {loading && (
        <div className="loading-state">
          <div className="spinner"></div>
          <p>Searching interviews and synthesizing answer...</p>
        </div>
      )}

      {!response && !loading && !error && (
        <div className="placeholder">
          <div className="placeholder-content">
            <p className="placeholder-title">💡 Example questions:</p>
            <ul className="example-queries">
              <li>
                <button
                  type="button"
                  className="example-button"
                  onClick={() => handleExampleQuestion('What does Brian Chesky say about hiring?')}
                >
                  What does Brian Chesky say about hiring?
                </button>
              </li>
              <li>
                <button
                  type="button"
                  className="example-button"
                  onClick={() => handleExampleQuestion('How do you build a growth loop?')}
                >
                  How do you build a growth loop?
                </button>
              </li>
              <li>
                <button
                  type="button"
                  className="example-button"
                  onClick={() => handleExampleQuestion('What makes a great product manager?')}
                >
                  What makes a great product manager?
                </button>
              </li>
              <li>
                <button
                  type="button"
                  className="example-button"
                  onClick={() => handleExampleQuestion('How should I think about pricing?')}
                >
                  How should I think about pricing?
                </button>
              </li>
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
