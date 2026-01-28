import React, { useState, useEffect } from 'react';
import './App.css';
import Header from './components/Header';
import QueryInterface from './components/QueryInterface';
import InteractiveMode from './components/InteractiveMode';
import InterviewsList from './components/InterviewsList';
import StatusBar from './components/StatusBar';

export default function App() {
  const [activeTab, setActiveTab] = useState('query'); // 'query', 'interactive', 'list'
  const [embeddingsCount, setEmbeddingsCount] = useState(0);

  useEffect(() => {
    // Check backend status on mount
    checkBackendStatus();
  }, []);

  const checkBackendStatus = async () => {
    try {
      const { ragAPI } = await import('./services/ragAPI');
      const status = await ragAPI.getEmbeddingsCount();
      setEmbeddingsCount(status.embeddings_count || 0);
    } catch (error) {
      console.error('Failed to check backend status:', error);
    }
  };

  return (
    <div className="app">
      <Header />
      <StatusBar embeddingsCount={embeddingsCount} />
      
      <div className="tabs-container">
        <div className="tabs">
          <button
            className={`tab ${activeTab === 'query' ? 'active' : ''}`}
            onClick={() => setActiveTab('query')}
          >
            🔍 Search
          </button>
          <button
            className={`tab ${activeTab === 'interactive' ? 'active' : ''}`}
            onClick={() => setActiveTab('interactive')}
          >
            💬 Conversation
          </button>
          <button
            className={`tab ${activeTab === 'list' ? 'active' : ''}`}
            onClick={() => setActiveTab('list')}
          >
            📖 Interviews
          </button>
        </div>
      </div>

      <main className="main-content">
        {activeTab === 'query' && <QueryInterface embeddingsCount={embeddingsCount} />}
        {activeTab === 'interactive' && <InteractiveMode embeddingsCount={embeddingsCount} />}
        {activeTab === 'list' && <InterviewsList />}
      </main>
    </div>
  );
}
