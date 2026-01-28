import React from 'react';
import './StatusBar.css';

export default function StatusBar({ embeddingsCount }) {
  const hasData = embeddingsCount > 0;

  return (
    <div className={`status-bar ${hasData ? 'ready' : 'warning'}`}>
      <div className="status-container">
        <div className="status-indicator">
          <span className={`indicator-dot ${hasData ? 'ready' : 'warning'}`}></span>
          <span className="status-text">
            {hasData ? (
              <>
                ✓ Ready to search • <strong>Interview transcripts</strong> loaded
              </>
            ) : (
              <>
                ⚠ No data loaded • Please run ingestion on the backend first
              </>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}
