import { useEffect, useMemo, useState } from 'react'
import './App.css'

type Citation = {
  id?: string
  name?: string
  source?: string
  snippet?: string
  rank?: number
  kind?: string
  types?: string
  image_thumbnail?: string
  image_sprite?: string
  image_hires?: string
}

type ChatMessage = {
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  heroImage?: string
  warning?: string | null
}

const starterPrompts = [
  'Explain Pikachu\'s type advantages in battle.',
  'What makes Bulbasaur a good beginner pick?',
  'Compare Charmander and Squirtle evolution lines.',
  'Summarize Squirtle\'s key abilities and stats.',
]

function App() {
  const apiBase = useMemo(() => {
    return import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api'
  }, [])
  const sessionId = useMemo(() => {
    const stored = localStorage.getItem('pokebuddy-session-id')
    if (stored) return stored
    const created = crypto.randomUUID()
    localStorage.setItem('pokebuddy-session-id', created)
    return created
  }, [])
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: 'assistant',
      content:
        "Hi Trainer! I'm your Pokebuddy study coach. Ask me about any Pokemon, moves, or stats, and I'll cite the dataset so you can study with confidence.",
    },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({})
  const [citationTabs, setCitationTabs] = useState<Record<string, 'snippet' | 'meta'>>({})
  const [suggestions, setSuggestions] = useState<string[]>([])

  const sendMessage = async (prompt: string) => {
    if (!prompt.trim() || loading) return
    setError(null)
    const userMessage: ChatMessage = { role: 'user', content: prompt }
    setMessages((prev) => [...prev, userMessage])
    setInput('')
    setLoading(true)

    try {
      const response = await fetch(`${apiBase}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: prompt, session_id: sessionId }),
      })

      if (!response.ok) {
        throw new Error('The study engine is taking a break. Try again soon.')
      }

      const payload = await response.json()
      const assistantMessage: ChatMessage = {
        role: 'assistant',
        content: payload.answer || 'I could not generate a response from the study set.',
        citations: payload.citations || [],
        heroImage: payload.hero_image,
        warning: payload.warning || null,
      }
      setMessages((prev) => [...prev, assistantMessage])
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Something went wrong.'
      setError(message)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: 'I hit a snag reaching the study engine. Check the backend and try again.',
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    void sendMessage(input)
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void sendMessage(input)
    }
  }

  useEffect(() => {
    if (!input.trim()) {
      setSuggestions([])
      return
    }
    const controller = new AbortController()
    const timeout = setTimeout(async () => {
      try {
        const response = await fetch(
          `${apiBase}/autocomplete?q=${encodeURIComponent(input.trim())}`,
          { signal: controller.signal }
        )
        if (!response.ok) return
        const payload = await response.json()
        setSuggestions(payload.results || [])
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setSuggestions([])
        }
      }
    }, 250)
    return () => {
      controller.abort()
      clearTimeout(timeout)
    }
  }, [input, apiBase])

  const pinnedPokemon = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const message = messages[i]
      if (message.role !== 'assistant' || !message.citations) continue
      const pokemon = message.citations.find((citation) => citation.kind === 'pokemon')
      if (pokemon?.name) return pokemon.name
    }
    return null
  }, [messages])

  const toggleSources = (key: string) => {
    setExpandedSources((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const setCitationTab = (key: string, tab: 'snippet' | 'meta') => {
    setCitationTabs((prev) => ({ ...prev, [key]: tab }))
  }

  const quickFilters = [
    { label: 'Moves', prompt: 'List notable moves for Pikachu.' },
    { label: 'Stats', prompt: 'Summarize Charizard base stats.' },
    { label: 'Type matchups', prompt: 'What is Water type strong against?' },
    { label: 'Items', prompt: 'What does Master Ball do?' },
    { label: 'Evolution', prompt: 'Show Bulbasaur evolution line.' },
  ]

  return (
    <div className="app">
      <header className="hero">
        <div>
          <p className="eyebrow">Pokedex Study Buddy</p>
          <h1>Pokebuddy: Study smarter with grounded Pokemon answers.</h1>
          <p className="subtitle">
            Retrieval-augmented guidance powered by the Purukitto dataset. Every response is tied to
            citations, so you can trust the facts while you train.
          </p>
          <div className="hero-actions">
            <button className="primary" type="button" onClick={() => sendMessage('Who is the fastest starter Pokemon?')}>
              Quick study
            </button>
            <button
              className="ghost"
              type="button"
              onClick={() => sendMessage('Give me a study card for Eevee evolution paths.')}
            >
              Build a study card
            </button>
          </div>
        </div>
        <div className="hero-card">
          <div className="hero-card-header">
            <span className="pulse" />
            Live from the dataset
          </div>
          <h3>Grounded answers only</h3>
          <p>
            Pokebuddy stays inside the Purukitto dataset and highlights the sources it used, helping
            you study for battles, trivia, and team building.
          </p>
          <div className="stat-grid">
            <div>
              <span>342</span>
              <small>Sample entries</small>
            </div>
            <div>
              <span>5</span>
              <small>Sources per answer</small>
            </div>
            <div>
              <span>RAG</span>
              <small>Grounded mode</small>
            </div>
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="study-panel">
          <div className="panel-card">
            <h2>Study Agenda</h2>
            <p>Pick a focus, then ask a question to build a study trail.</p>
            <div className="chip-grid">
              {['Starters', 'Legendary', 'Type matchups', 'Abilities', 'Evolution', 'Movesets'].map(
                (chip) => (
                  <button key={chip} type="button" className="chip" onClick={() => sendMessage(`Explain ${chip} highlights.`)}>
                    {chip}
                  </button>
                )
              )}
            </div>
          </div>
          <div className="panel-card">
            <h2>Battle Notes</h2>
            <ul>
              <li>Check type advantages before picking a lead Pokemon.</li>
              <li>Compare base stats to decide offensive vs defensive roles.</li>
              <li>Use citations to revisit key facts after each question.</li>
            </ul>
          </div>
          <div className="panel-card callout">
            <h2>Confidence Meter</h2>
            <p>
              Ask for a recap after every chat. Pokebuddy will summarize using the same citations so
              you can study with precision.
            </p>
          </div>
        </section>

        <section className="chat-panel">
          <div className="chat-header">
            <div>
              <h2>Study Chat</h2>
              <p>Ask anything about Pokemon stats, traits, and evolution lines.</p>
            </div>
            <div className="status">
              <span className={loading ? 'dot active' : 'dot'} />
              {loading ? 'Retrieving sources...' : 'Ready to study'}
            </div>
          </div>

          <div className="context-bar">
            <div>
              <strong>Context</strong>
              <span>{pinnedPokemon ? `Studying ${pinnedPokemon}` : 'No active focus yet'}</span>
            </div>
            <div className="confidence">
              <span>Confidence</span>
              <strong>{Math.min(100, (messages[messages.length - 1]?.citations?.length || 0) * 20)}%</strong>
            </div>
          </div>

          <div className="quick-filters">
            {quickFilters.map((filter) => (
              <button key={filter.label} type="button" onClick={() => sendMessage(filter.prompt)}>
                {filter.label}
              </button>
            ))}
          </div>

          <div className="chat-window">
            {messages.map((message, index) => {
              const prev = messages[index - 1]
              const grouped = prev?.role === message.role
              return (
              <div
                key={`${message.role}-${index}`}
                className={`message ${message.role}${grouped ? ' grouped' : ''}`}
              >
                <div className="bubble">
                  {message.heroImage && (
                    <div className="hero-image">
                      <img src={message.heroImage} alt="Pokemon" />
                    </div>
                  )}
                  {message.warning && (
                    <div className="warning-banner">{message.warning}</div>
                  )}
                  <p>{message.content}</p>
                  {message.citations && message.citations.length > 0 && (
                    <div className="citations">
                      <div className="citation-header-row">
                        <span>Sources</span>
                        <button
                          type="button"
                          className="toggle-sources"
                          onClick={() => toggleSources(`${message.role}-${index}`)}
                        >
                          {expandedSources[`${message.role}-${index}`] ? 'Hide' : 'Show'} details
                        </button>
                      </div>
                      {expandedSources[`${message.role}-${index}`] && (
                        <div className="citation-list">
                        {message.citations.map((citation) => {
                          const citationKey = `${message.role}-${index}-${citation.id}-${citation.rank}`
                          const activeTab = citationTabs[citationKey] || 'snippet'
                          return (
                          <div key={citationKey} className="citation">
                            <div className="citation-header">
                              {citation.image_thumbnail && (
                                <img src={citation.image_thumbnail} alt={citation.name || 'Pokemon'} />
                              )}
                              <div>
                                <strong>
                                  [{citation.rank}] {citation.name || 'Pokemon entry'}
                                </strong>
                                {citation.kind && (
                                  <span className="citation-kind">
                                    {citation.kind}
                                    {citation.types ? ` · ${citation.types}` : ''}
                                  </span>
                                )}
                              </div>
                            </div>
                            <div className="citation-tabs">
                              <button
                                type="button"
                                className={activeTab === 'snippet' ? 'active' : ''}
                                onClick={() => setCitationTab(citationKey, 'snippet')}
                              >
                                Snippet
                              </button>
                              <button
                                type="button"
                                className={activeTab === 'meta' ? 'active' : ''}
                                onClick={() => setCitationTab(citationKey, 'meta')}
                              >
                                Meta
                              </button>
                            </div>
                            {activeTab === 'snippet' ? (
                              <p>{citation.snippet}</p>
                            ) : (
                              <p>
                                Source: {citation.source || 'Local dataset'}
                                {citation.types ? ` · Types: ${citation.types}` : ''}
                              </p>
                            )}
                          </div>
                        )})}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )})}
            {loading && (
              <div className="message assistant grouped">
                <div className="bubble typing">
                  <span className="dotting" />
                  <span className="dotting" />
                  <span className="dotting" />
                  <span className="typing-text">Thinking...</span>
                </div>
              </div>
            )}
          </div>

          <div className="suggestions">
            {starterPrompts.map((prompt) => (
              <button key={prompt} type="button" onClick={() => sendMessage(prompt)}>
                {prompt}
              </button>
            ))}
          </div>

          <form className="composer" onSubmit={handleSubmit}>
            <div className="input-wrap">
              <textarea
                placeholder="Ask about a Pokemon, move, or type matchup..."
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={handleKeyDown}
                rows={3}
              />
              <button type="submit" disabled={loading}>
                Send
              </button>
            </div>
            {suggestions.length > 0 && (
              <div className="autocomplete">
                {suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    onClick={() => {
                      setInput(suggestion)
                      setSuggestions([])
                    }}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            )}
            {error && <p className="error">{error}</p>}
            <p className="hint">Grounded answers pull from the local Purukitto dataset.</p>
          </form>
        </section>
      </main>
    </div>
  )
}

export default App
