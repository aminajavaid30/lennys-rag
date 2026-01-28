import React, { useState, useEffect, useRef } from 'react';
import { ragAPI } from '../services/ragAPI';
import './InteractiveMode.css';

export default function InteractiveMode({ embeddingsCount }) {
  const [sessionId, setSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [sessionActive, setSessionActive] = useState(false);
  const [expandedSources, setExpandedSources] = useState(new Set());
  const messagesEndRef = useRef(null);

  const toggleSourcesExpanded = (messageId) => {
    const newExpanded = new Set(expandedSources);
    if (newExpanded.has(messageId)) {
      newExpanded.delete(messageId);
    } else {
      newExpanded.add(messageId);
    }
    setExpandedSources(newExpanded);
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const startSession = async () => {
    if (embeddingsCount === 0) {
      setError('No embeddings loaded. Please run ingestion on the backend first.');
      return;
    }

    try {
      const result = await ragAPI.startSession();
      setSessionId(result.session_id);
      setSessionActive(true);
      setError(null);
      setMessages([
        {
          id: 'welcome',
          type: 'assistant',
          content: 'Welcome to the conversation! I\'m ready to discuss insights from Lenny\'s interviews. Ask me anything about product, growth, and leadership.',
        },
      ]);
    } catch (err) {
      setError(err.message);
    }
  };

  const endSession = async () => {
    if (!sessionId) return;

    try {
      await ragAPI.endSession(sessionId);
      setSessionActive(false);
      setSessionId(null);
      setMessages([]);
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  };

  const sendMessage = async (e) => {
    e.preventDefault();

    if (!inputValue.trim() || !sessionId) return;

    const userMessage = {
      id: Date.now().toString(),
      type: 'user',
      content: inputValue,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInputValue('');
    setLoading(true);
    setError(null);

    try {
      const result = await ragAPI.querySession(sessionId, inputValue);

      const assistantMessage = {
        id: (Date.now() + 1).toString(),
        type: 'assistant',
        content: result.answer,
        sources: result.sources,
        chunks: result.retrieved_chunks,
        confidence: result.confidence,
        response_time: result.response_time,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (!sessionActive) {
    return (
      <div className="interactive-mode">
        <div className="session-init">
          <div className="init-header">
            <h2>💬 Multi-turn Conversation</h2>
            <p>Start a conversation with the wisdom from Lenny's interviews</p>
          </div>

          <div className="init-features">
            <div className="feature">
              <span className="feature-icon">🔄</span>
              <h3>Contextual Responses</h3>
              <p>Answers build on previous questions in the conversation</p>
            </div>
            <div className="feature">
              <span className="feature-icon">📚</span>
              <h3>Consistent Context</h3>
              <p>System remembers your conversation history</p>
            </div>
            <div className="feature">
              <span className="feature-icon">🎯</span>
              <h3>Deep Dives</h3>
              <p>Explore topics in depth across multiple messages</p>
            </div>
          </div>

          {error && (
            <div className="error-message">
              <span>⚠️ {error}</span>
            </div>
          )}

          <button
            className="start-button"
            onClick={startSession}
            disabled={embeddingsCount === 0}
          >
            {embeddingsCount === 0 ? '⚠️ No Data Loaded' : '▶️ Start Conversation'}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="interactive-mode">
      <div className="conversation-container">
        <div className="messages-list">
          {messages.map((message) => (
            <div key={message.id} className={`message ${message.type}`}>
              <div className="message-avatar">
                {message.type === 'user' ? '👤' : '֎'}
              </div>
              <div className="message-content">
                <p className="message-text">{message.content}</p>
                {message.type === 'assistant' && (
                  (message.response_time !== undefined || (message.sources && message.sources.length > 0)) && (
                    <div className="message-metadata">
                      <div className="metadata-left">
                        {message.response_time !== undefined && (
                          <span className="message-timing">
                            ⏱️ {message.response_time.toFixed(2)}s
                          </span>
                        )}
                      </div>
                      <div className="metadata-right">
                        {message.sources && message.sources.length > 0 && (
                          <div className="message-sources">
                            <button
                              className="sources-toggle"
                              onClick={() => toggleSourcesExpanded(message.id)}
                              title="Click to expand sources"
                            >
                              📌 {message.sources.length} {message.sources.length === 1 ? 'source' : 'sources'}
                            </button>
                            {expandedSources.has(message.id) && (
                              <div className="sources-expanded">
                                {message.sources.map((source, idx) => (
                                  <div key={idx} className="source-file">
                                    📄 {source}
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  )
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="message assistant loading">
              <div className="message-avatar">֎</div>
              <div className="message-content">
                <div className="typing-indicator">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div className="conversation-input-area">
          {error && (
            <div className="error-message">
              <span>⚠️ {error}</span>
            </div>
          )}

          <form className="message-form" onSubmit={sendMessage}>
            <input
              type="text"
              placeholder="Ask follow-up questions..."
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              disabled={loading}
              className="message-input"
            />
            <button type="submit" disabled={loading} className="send-button">
              {loading ? '⏳' : '📤'}
            </button>
          </form>

          <button className="end-session-button" onClick={endSession}>
            ✕ End Conversation
          </button>
        </div>
      </div>
    </div>
  );
}
