import { useState } from 'react';
import { Send, Bot, User } from 'lucide-react';
import api from '../servises/api'; 
import ReactMarkdown from 'react-markdown'

export default function AIChat({ mlResults, tuneResults }) {
  const [messages, setMessages] = useState([
    { role: 'ai', text: 'Привет! Я ИИ-помощник по разработке ВАК. Хотите, я подскажу, какую модель выбрать?' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const handleSend = async () => {
    if (!input.trim()) return;

    // Исправлено: sender -> role
    const userMessage = { id: Date.now(), role: 'user', text: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    
    // Исправлено: setIsTyping -> setIsLoading
    setIsLoading(true);

      try {
        let contextData = null;
        if (mlResults) {
          contextData = {
            train_rows: mlResults.final_rows,
            test_rows: mlResults.test_rows,
            outliers_removed: (mlResults.hard_outliers || 0) + (mlResults.ensemble_anomalies || 0),
            
            base_models_metrics: mlResults.metrics.map(({ plot_image, ...rest }) => rest),
            optuna_tuned_metrics: tuneResults
            ? tuneResults.map(({ plot_image, ...rest }) => rest)
            : "Тюнинг Optuna еще не запускался"
          };
        }
  

      const response = await api.post('/chat', { 
        message: userMessage.text,
        context: contextData
      });

      // Исправлено: sender -> role
      const aiMessage = { id: Date.now(), role: 'ai', text: response.data.reply };
      setMessages(prev => [...prev, aiMessage]);
    } catch (error) {
      console.error(error);
    } finally {
      // Исправлено: setIsTyping -> setIsLoading
      setIsLoading(false);
    }
  };

  return (
    <div className="w-96 bg-white border-l border-gray-200 flex flex-col shadow-xl z-10">
      <div className="p-4 bg-blue-600 text-white flex items-center gap-2 shadow-md">
        <Bot size={24} />
        <h3 className="font-semibold text-lg">ВАК Эксперт (LLM)</h3>
      </div>
      
      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-slate-50">
        {messages.map((msg, idx) => (
          <div key={idx} className={`flex gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}>
            <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${msg.role === 'user' ? 'bg-blue-100 text-blue-600' : 'bg-green-100 text-green-600'}`}>
              {msg.role === 'user' ? <User size={18} /> : <Bot size={18} />}
            </div>
            <div className={`p-3 rounded-lg text-sm max-w-[75%] ${msg.role === 'user' ? 'bg-blue-600 text-white rounded-tr-none' : 'bg-white border border-gray-200 text-gray-800 rounded-tl-none shadow-sm'}`}>
              <div className="text-sm space-y-2 prose prose-sm max-w-none">
                <ReactMarkdown>{msg.text}</ReactMarkdown>
              </div>
            </div>
          </div>
        ))}
        {isLoading && (
          <div className="flex gap-3">
             <div className="w-8 h-8 rounded-full bg-green-100 text-green-600 flex items-center justify-center shrink-0">
               <Bot size={18} />
             </div>
             <div className="p-3 bg-white border border-gray-200 rounded-lg rounded-tl-none text-sm text-gray-400">
               Думает...
             </div>
          </div>
        )}
      </div>

      <div className="p-4 bg-white border-t border-gray-200">
        <div className="relative">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyPress={(e) => e.key === 'Enter' && handleSend()}
            placeholder="Задайте вопрос ИИ..."
            className="w-full pl-4 pr-12 py-3 bg-gray-100 border-transparent rounded-full focus:bg-white focus:border-blue-500 focus:ring-2 focus:ring-blue-200 outline-none transition-all"
          />
          <button 
            onClick={handleSend}
            disabled={isLoading || !input.trim()}
            className="absolute right-2 top-2 p-1.5 bg-blue-600 text-white rounded-full hover:bg-blue-700 disabled:bg-gray-400 transition-colors"
          >
            <Send size={18} />
          </button>
        </div>
      </div>
    </div>
  );
}