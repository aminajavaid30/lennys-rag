import React, { useState, useEffect } from 'react';
import { ragAPI } from '../services/ragAPI';
import './InterviewsList.css';

export default function InterviewsList() {
  const [interviews, setInterviews] = useState([]);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchInterviews();
  }, []);

  const fetchInterviews = async () => {
    setLoading(true);
    setError(null);

    try {
      // Try to get status (available vs ingested)
      try {
        const statusData = await ragAPI.getInterviewsStatus();
        setStatus(statusData);
        setInterviews(statusData.available || []);
      } catch (statusError) {
        // Fallback to simple list if status endpoint not available
        console.warn('Status endpoint not available, falling back to simple list');
        const result = await ragAPI.listInterviews();
        setInterviews(result.interviews || []);
        setStatus(null);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const isIngested = (interview) => {
    if (!status || !status.ingested) return false;
    return status.ingested.includes(interview);
  };

  return (
    <div className="interviews-list">
      <div className="list-header">
        <h2>📖 All Interviews</h2>
        <p>
          {status
            ? `${status.total_ingested} ingested of ${status.total_available} available`
            : `${interviews.length} interviews available`
          }
        </p>
      </div>

      {error && (
        <div className="error-message">
          <span>⚠️ {error}</span>
        </div>
      )}

      {loading ? (
        <div className="loading-state">
          <div className="spinner"></div>
          <p>Loading interviews...</p>
        </div>
      ) : interviews.length === 0 ? (
        <div className="empty-state">
          <p>No interviews found. Check that interview files exist in the data directory.</p>
        </div>
      ) : (
        <>
          <div className="interviews-grid">
            {interviews.map((interview, index) => {
              const ingested = isIngested(interview);
              return (
                <div key={index} className={`interview-card ${ingested ? 'ingested' : 'pending'}`}>
                  <div className="interview-number">{index + 1}</div>
                  <div className="interview-name">{interview}</div>
                  <div className="interview-status">
                    {ingested ? (
                      <span className="status-badge ingested-badge">✅ Ingested</span>
                    ) : (
                      <span className="status-badge pending-badge">⏳ Not Ingested</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          {status && status.not_ingested && status.not_ingested.length > 0 && (
            <div className="ingestion-notice">
              <p>
                ℹ️ <strong>{status.not_ingested.length}</strong> interview(s) not yet ingested.
                Run the ingestion process on the backend to process them.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
