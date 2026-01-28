import React from 'react';
import './ResponseDisplay.css';

export default function ResponseDisplay({ response }) {
  const { query, answer, sources = [], retrieved_chunks = [], confidence, response_time } = response;
  
  // Format response time
  const formattedTime = response_time !== undefined 
    ? response_time < 1 
      ? `${(response_time * 1000).toFixed(0)}ms`
      : `${response_time.toFixed(1)}s`
    : 'N/A';

  return (
    <div className="response-display">
      <div className="response-section">
        <h3>💭 Answer</h3>
        <div className="answer-text">
          <p>{answer}</p>
        </div>
      </div>

      <div className="response-meta">
        <div className="meta-item">
          <span className="meta-label">Response Time</span>
          <span className="meta-value">{formattedTime}</span>
        </div>

        <div className="meta-item">
          <span className="meta-label">Confidence</span>
          <div className="confidence-bar">
            <div 
              className="confidence-fill" 
              style={{ width: `${(confidence || 0) * 100}%` }}
            ></div>
          </div>
          <span className="meta-value">{((confidence || 0) * 100).toFixed(0)}%</span>
        </div>

        {retrieved_chunks && retrieved_chunks.length > 0 && (
          <div className="meta-item">
            <span className="meta-label">Sources Used</span>
            <span className="meta-value">{retrieved_chunks.length} interview sources</span>
          </div>
        )}
      </div>

      {sources && sources.length > 0 && (
        <div className="response-section">
          <h3>📚 Sources</h3>
          <ul className="sources-list">
            {sources.map((source, idx) => (
              <li key={idx} className="source-item">
                {source}
              </li>
            ))}
          </ul>
        </div>
      )}

      {retrieved_chunks && retrieved_chunks.length > 0 && (
        <div className="response-section">
          <h3>📖 Retrieved Passages ({retrieved_chunks.length})</h3>
          <div className="chunks-container">
            {retrieved_chunks.map((chunk, idx) => (
              <div key={idx} className="chunk-card">
                <div className="chunk-header">
                  <span className="chunk-speaker">{chunk.speaker}</span>
                  <span className="chunk-timestamp">{chunk.timestamp}</span>
                </div>
                <p className="chunk-content">{chunk.content}</p>
                <span className="chunk-source">{chunk.source_file}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
