import { useEffect, useRef, useState } from 'react';
import { Send, Bot, User } from 'lucide-react';
import api from '../servises/api';
import ReactMarkdown from 'react-markdown';
import ZoomableImage from './ZoomableImage';

export default function AIChat({ mlResults, tuneResults, outlierCard, onApplyOutliers }) {
  const [messages, setMessages] = useState([
    { id: 'welcome', role: 'ai', text: 'Привет! Я ИИ-помощник по разработке ВАК. После запуска обработки пришлю ящики с усами и список признаков — отметьте те, где видите выбросы.' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [applyingId, setApplyingId] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    if (!outlierCard) return;
    setMessages((prev) => {
      if (prev.some((message) => message.id === outlierCard.id)) return prev;
      const lockedPrev = prev.map((message) => (
        message.kind === 'outliers' && message.task === outlierCard.task
          ? { ...message, locked: true }
          : message
      ));
      return [...lockedPrev, { ...outlierCard, locked: false, done: false, error: null }];
    });
  }, [outlierCard]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const toggleFeature = (messageId, name) => {
    setMessages((prev) => prev.map((message) => {
      if (message.id !== messageId || message.locked) return message;
      const selected = message.selected.includes(name)
        ? message.selected.filter((feature) => feature !== name)
        : [...message.selected, name];
      return { ...message, selected };
    }));
  };

  const applyOutliers = async (message) => {
    setApplyingId(message.id);
    setMessages((prev) => prev.map((item) => (
      item.id === message.id ? { ...item, error: null } : item
    )));
    try {
      const trained = await onApplyOutliers(message.task, message.selected);
      const trainedNames = (trained?.metrics || []).map((model) => model.name);
      setMessages((prev) => prev.map((item) => (
        item.id === message.id ? { ...item, locked: true, done: true, trainedNames } : item
      )));
    } catch (error) {
      const text = error?.response?.data?.message || error.message || 'Не удалось обучить модели';
      setMessages((prev) => prev.map((item) => (
        item.id === message.id ? { ...item, error: text } : item
      )));
    } finally {
      setApplyingId(null);
    }
  };

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = { id: Date.now(), role: 'user', text: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      let contextData = null;
      if (mlResults) {
        contextData = {
          train_rows: mlResults.final_rows,
          test_rows: mlResults.test_rows,
          cv_folds: mlResults.cv_folds,
          outlier_features: mlResults.outlier_features,
          outliers_removed: (mlResults.hard_outliers || 0) + (mlResults.ensemble_anomalies || 0),
          base_models_metrics: mlResults.metrics.map(({ plot_image, ...rest }) => rest),
          optuna_tuned_metrics: tuneResults
            ? tuneResults.map(({ plot_image, ...rest }) => rest)
            : 'Тюнинг Optuna еще не запускался',
        };
      }

      const response = await api.post('/chat', {
        message: userMessage.text,
        context: contextData,
      });

      const aiMessage = { id: Date.now() + 1, role: 'ai', text: response.data.reply };
      setMessages((prev) => [...prev, aiMessage]);
    } catch (error) {
      console.error(error);
      setMessages((prev) => [...prev, {
        id: Date.now() + 1,
        role: 'ai',
        text: 'Не удалось получить ответ. Проверьте, что бэкенд запущен.',
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="w-105 shrink-0 bg-white border-l border-gray-200 flex flex-col shadow-xl z-10">
      <div className="p-4 bg-blue-600 text-white flex items-center gap-2 shadow-md">
        <Bot size={24} />
        <h3 className="font-semibold text-lg">ВАК Эксперт (LLM)</h3>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-slate-50">
        {messages.map((msg) => (
          <div key={msg.id} className={`flex gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}>
            <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${msg.role === 'user' ? 'bg-blue-100 text-blue-600' : 'bg-green-100 text-green-600'}`}>
              {msg.role === 'user' ? <User size={18} /> : <Bot size={18} />}
            </div>
            <div className={`p-3 rounded-lg text-sm ${msg.kind === 'outliers' ? 'max-w-[calc(100%-2.75rem)]' : 'max-w-[75%]'} ${msg.role === 'user' ? 'bg-blue-600 text-white rounded-tr-none' : 'bg-white border border-gray-200 text-gray-800 rounded-tl-none shadow-sm'}`}>
              {msg.kind === 'outliers' ? (
                <div className="space-y-3">
                  <p className="text-xs font-medium text-blue-700">{msg.taskLabel}</p>
                  <p>{msg.text}</p>
                  {msg.image && (
                    <ZoomableImage
                      src={`data:image/png;base64,${msg.image}`}
                      alt="Ящики с усами по признакам"
                      className="w-full h-auto rounded-md border border-gray-200"
                    />
                  )}
                  <div className="space-y-1.5">
                    {msg.features.map((feature) => (
                      <label key={feature.name} className="flex items-start gap-2 text-sm text-gray-800">
                        <input
                          type="checkbox"
                          className="mt-0.5 accent-green-600"
                          checked={msg.selected.includes(feature.name)}
                          disabled={msg.locked || applyingId === msg.id}
                          onChange={() => toggleFeature(msg.id, feature.name)}
                        />
                        <span>
                          <span className="font-medium">{feature.name}</span>
                          <span className="block text-xs text-gray-500">
                            за усами: {feature.iqr_outliers}, |Z| &gt; 3: {feature.z_outliers}
                          </span>
                        </span>
                      </label>
                    ))}
                  </div>
                  {msg.error && <p className="text-xs text-red-600">{msg.error}</p>}
                  {msg.done ? (
                    <p className="text-xs text-green-700">
                      Выбросы сняты по отмеченным признакам. Обучены: {(msg.trainedNames || []).join(', ') || 'модели'}.
                    </p>
                  ) : (
                    <button
                      type="button"
                      onClick={() => applyOutliers(msg)}
                      disabled={msg.locked || applyingId === msg.id}
                      className="w-full py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:bg-gray-400"
                    >
                      {applyingId === msg.id ? 'Убираю выбросы и обучаю...' : 'Убрать выбросы и обучить'}
                    </button>
                  )}
                </div>
              ) : (
                <div className="text-sm space-y-2 prose prose-sm max-w-none">
                  <ReactMarkdown>{msg.text}</ReactMarkdown>
                </div>
              )}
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
        <div ref={bottomRef} />
      </div>

      <div className="p-4 bg-white border-t border-gray-200">
        <div className="relative">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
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
