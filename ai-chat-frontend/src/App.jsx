import { useState, useRef, useEffect } from 'react';
import './App.css';

function App() {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMsg = { role: 'user', content: input };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsLoading(true);

    // 新增字段：sources(溯源) 和 metaTiming(耗时)
    setMessages(prev => [
      ...prev, 
      { role: 'assistant', content: '', statusMsg: '🚀 正在连接 AI 引擎...', sources: [], metaTiming: null }
    ]);

    try {
      const response = await fetch('http://127.0.0.1:8000/api/v1/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: input, top_k: 3 }),
      });

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunkStr = decoder.decode(value, { stream: true });
        const lines = chunkStr.split('\n');
        
        for (let line of lines) {
          if (line.startsWith('data: ')) {
            const dataStr = line.replace('data: ', '').trim();
            if (!dataStr) continue;

            const data = JSON.parse(dataStr);

            setMessages(prev => {
              const newMessages = [...prev];
              const lastIndex = newMessages.length - 1;
              const lastMsg = { ...newMessages[lastIndex] }; 

              if (data.status === 'info') {
                lastMsg.statusMsg = data.msg; 
              } else if (data.status === 'generating') {
                lastMsg.statusMsg = ''; 
                lastMsg.content += data.chunk; 
              } else if (data.status === 'meta') {
                // 💡 接收后端传来的溯源和耗时数据
                lastMsg.sources = data.sources;
                lastMsg.metaTiming = { timings: data.timings, total: data.total_time };
              } else if (data.status === 'done') {
                lastMsg.statusMsg = ''; 
              }
              
              newMessages[lastIndex] = lastMsg;
              return newMessages;
            });
          }
        }
      }
    } catch (error) {
      console.error("请求失败", error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <header className="chat-header">企业级 RAG 智能数字员工</header>
      
      <main className="chat-window">
        {messages.map((msg, index) => (
          <div key={index} className={`message-row ${msg.role}`}>
            <div className={`message-bubble ${msg.role}`}>
              {msg.role === 'assistant' && msg.statusMsg && (
                <div className="status-indicator">
                  <span className="spinner">⚙️</span> {msg.statusMsg}
                </div>
              )}
              
              <div className="content">{msg.content}</div>

              {/* 💡 渲染可折叠的溯源和耗时小框子 */}
              {msg.role === 'assistant' && !msg.statusMsg && msg.metaTiming && (
                <details className="meta-details">
                  <summary className="meta-summary">
                    <span>📊 查看参考来源与系统耗时 ({msg.metaTiming.total})</span>
                  </summary>
                  <div className="meta-card">
                    {/* 💡 渲染带有片段的文档来源列表 */}
                    {msg.sources && msg.sources.length > 0 && (
                       <div className="source-list">
                         <strong>📚 知识溯源:</strong> 
                         <div className="source-items-container">
                           {msg.sources.map((src, idx) => (
                             <div key={idx} className="source-item">
                               <div className="source-name">📄 {src.name}</div>
                               <div className="source-snippet">"{src.snippet}"</div>
                             </div>
                           ))}
                         </div>
                       </div>
                    )}
                    <div className="timing-list">
                       <strong>⏱️ 阶段耗时:</strong>
                       <span>路由: {msg.metaTiming.timings.router}</span>
                       <span>重写: {msg.metaTiming.timings.rewrite}</span>
                       <span>召回: {msg.metaTiming.timings.retrieval}</span>
                       <span>精排: {msg.metaTiming.timings.rerank}</span>
                       <span>LLM生成: {msg.metaTiming.timings.llm}</span>
                    </div>
                  </div>
                </details>
              )}
            </div>
          </div>
        ))}
        <div ref={messagesEndRef} />
      </main>

      <footer className="chat-input-area">
        <input 
          type="text" 
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
          placeholder="向企业知识库或设备告警提问..."
          disabled={isLoading}
        />
        <button onClick={sendMessage} disabled={isLoading || !input.trim()}>发送</button>
      </footer>
    </div>
  );
}

export default App;