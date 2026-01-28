# Lenny's RAG Frontend

A modern React frontend for Lenny's RAG system - a Retrieval-Augmented Generation system built on interview transcripts from Lenny Rachitsky's podcast.

## Features

- **🔍 Single Query Search**: Ask questions and get AI-powered answers from interview transcripts
- **💬 Multi-turn Conversations**: Have contextual conversations where the system remembers previous messages
- **📖 Interview Browser**: Browse and search through all available interviews
- **✨ Beautiful UI**: Modern, responsive design inspired by Lenny's Wisdom Hub
- **📊 Confidence Scores**: See how confident the system is in its answers
- **📚 Source Citations**: View the exact passages from interviews that informed the answer

## Quick Start

### Prerequisites

- Node.js 16+
- npm or yarn
- Backend API running on `http://localhost:8000`

### Installation

```bash
cd src/frontend
npm install
```

### Development

```bash
npm run dev
```

The frontend will be available at `http://localhost:5173`

### Build for Production

```bash
npm run build
```

The built files will be in the `dist/` directory.

## Project Structure

```
src/frontend/
├── public/              # Static assets
├── src/
│   ├── components/      # React components
│   │   ├── Header.jsx         # Top header
│   │   ├── StatusBar.jsx       # System status indicator
│   │   ├── QueryInterface.jsx  # Single query interface
│   │   ├── InteractiveMode.jsx # Multi-turn conversation
│   │   ├── InterviewsList.jsx  # Interview browser
│   │   └── ResponseDisplay.jsx # Answer display
│   ├── services/
│   │   └── ragAPI.js    # API service for backend calls
│   ├── App.jsx          # Main app component
│   ├── index.css        # Global styles
│   └── main.jsx         # Entry point
├── index.html           # HTML template
├── vite.config.js       # Vite configuration
└── package.json
```

## API Integration

The frontend communicates with the backend API at `http://localhost:8000/api/`. Key endpoints:

- `GET /api/status` - Check system status and embeddings count
- `POST /api/query` - Single query
- `POST /api/session/start` - Start conversation session
- `POST /api/session/{id}/query` - Query within session
- `POST /api/session/{id}/end` - End session
- `GET /api/interviews` - List available interviews

## Backend Setup

The frontend requires the backend API to be running. To start it:

```bash
cd src/backend
python -m pip install -r requirements.txt
python api.py
```

The backend will start on `http://localhost:8000`.

### First Time Setup

Before using the frontend, you need to ingest interview data:

```bash
cd src/backend
python main.py ingest          # Ingest sample data
# or
python main.py ingest --full   # Ingest full dataset
```

## UI Sections

### 🔍 Search Tab
- Single query interface
- Instant results with citations
- Shows confidence scores and source passages
- Example questions provided

### 💬 Conversation Tab
- Start a multi-turn conversation
- System remembers context from previous messages
- Follow-up questions build on earlier discussion
- Inline confidence and source indicators

### 📖 Interviews Tab
- Browse all {N} available interviews
- Search by guest name
- See the complete list of speakers

## Styling

The frontend uses CSS variables for theming and is fully responsive. Key colors:

- Primary: Orange (`#FFA500`)
- Secondary: Dark Gray (`#333333`)
- Success: Green (`#4caf50`)
- Error: Red (`#f44336`)

## Browser Support

- Chrome/Edge 90+
- Firefox 88+
- Safari 14+
- Mobile browsers (iOS Safari, Chrome Mobile)

## Troubleshooting

### "No response from server"
Make sure the backend API is running on `http://localhost:8000`

```bash
cd src/backend
python api.py
```

### "No embeddings loaded"
Run the ingestion command first:

```bash
cd src/backend
python main.py ingest
```

### CORS errors
The frontend is configured to work with the backend API. If you change the API URL, update the `baseURL` in `src/services/ragAPI.js`.

## Development Notes

- Built with React 18 + Vite
- Uses Axios for API calls
- No external UI libraries (pure CSS)
- Responsive mobile-first design

## License

Same as the main Lenny's RAG project
