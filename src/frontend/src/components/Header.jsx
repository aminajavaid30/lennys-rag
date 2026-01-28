import React from 'react';
import './Header.css';

export default function Header() {
  return (
    <header className="header">
      <div className="header-container">
        <div className="logo">
          <span className="logo-icon">🦉</span>
          <h1>Lenny's Wisdom Hub</h1>
        </div>
        <p className="tagline">Learn from the best</p>
      </div>
    </header>
  );
}
