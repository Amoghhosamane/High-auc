import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import {
    Send,
    Upload,
    FileText,
    Activity,
    ShieldCheck,
    Clock,
    ChevronRight,
    Loader2,
    AlertCircle,
    Plus,
    Sparkles,
    CheckCircle2,
    Menu,
    Cpu,
    BookOpen
} from 'lucide-react';

const App = () => {
    const [question, setQuestion] = useState('');
    const [loading, setLoading] = useState(false);
    const [messages, setMessages] = useState([]);
    const [uploading, setUploading] = useState(false);
    const [suggestions, setSuggestions] = useState([]);
    const [msg, setMsg] = useState({ text: '', type: '' });
    const [sidebarOpen, setSidebarOpen] = useState(true);
    const chatEndRef = useRef(null);
    const fileInputRef = useRef(null);

    const scrollToBottom = () => {
        chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    };

    useEffect(() => {
        scrollToBottom();
    }, [messages, loading]);

    useEffect(() => {
        fetchSuggestions();
    }, []);

    const fetchSuggestions = async () => {
        try {
            const res = await axios.get('/api/suggested-questions');
            setSuggestions(res.data);
        } catch (err) {
            console.error("Failed to fetch suggestions");
        }
    };

    const handleAsk = async (e, forcedQuestion = null) => {
        if (e) e.preventDefault();
        const q = forcedQuestion || question;
        if (!q.trim() || loading) return;

        const newQuestionMsg = { role: 'user', content: q };
        setMessages(prev => [...prev, newQuestionMsg]);
        setQuestion('');
        setLoading(true);

        try {
            const res = await axios.post('/api/ask', { question: q });
            const answerMsg = {
                role: 'assistant',
                content: res.data.answer,
                confidence: res.data.confidence,
                latency: res.data.latency_ms,
                sources: res.data.sources,
                citations: res.data.citations
            };
            setMessages(prev => [...prev, answerMsg]);
            if (messages.length % 5 === 0) fetchSuggestions();
        } catch (err) {
            setMessages(prev => [...prev, {
                role: 'assistant',
                content: 'Error: Engine unreachable.',
                isError: true
            }]);
        } finally {
            setLoading(false);
        }
    };

    const handleUpload = async (e) => {
        const files = e.target.files;
        if (!files.length) return;

        setUploading(true);
        setMsg({ text: 'Uploading files...', type: 'info' });

        const formData = new FormData();
        for (let file of files) {
            formData.append('files', file);
        }

        try {
            const res = await axios.post('/api/upload', formData, {
                headers: { 'Content-Type': 'multipart/form-data' }
            });
            setMsg({ text: 'Knowledge base updated.', type: 'success' });
            fetchSuggestions();
            setTimeout(() => setMsg({ text: '', type: '' }), 3000);
        } catch (err) {
            setMsg({ text: 'Upload failed.', type: 'error' });
            setTimeout(() => setMsg({ text: '', type: '' }), 3000);
        } finally {
            setUploading(false);
        }
    };

    const resetChat = () => {
        setMessages([]);
        setQuestion('');
    };

    return (
        <div className="flex h-screen bg-black text-white overflow-hidden font-sans">

            {/* Sidebar */}
            <motion.aside
                initial={false}
                animate={{ width: sidebarOpen ? 260 : 0, opacity: sidebarOpen ? 1 : 0 }}
                className="sidebar flex flex-col border-r border-[#ffffff10] overflow-hidden bg-[#171717]"
            >
                <div className="p-4">
                    <button
                        onClick={resetChat}
                        className="w-full flex items-center justify-center gap-2 px-4 py-3 bg-[#222] hover:bg-[#333] rounded-xl transition-all text-sm font-bold border border-[#ffffff10] text-[#fff]"
                    >
                        <Plus size={18} />
                        New Chat
                    </button>
                </div>

                <div className="flex-30 overflow-y-auto px-4 py-2 space-y-1">
                    <div className="text-[10px] font-black text-[#888] px-2 py-3 uppercase tracking-widest">
                        History
                    </div>
                    {[
                        { name: "Active Dataset", icon: <BookOpen size={14} /> },
                        { name: "Recent Analysis", icon: <FileText size={14} /> }
                    ].map((item, id) => (
                        <button key={id} className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl hover:bg-[#222] text-[13px] text-white transition-all text-left">
                            <span className="shrink-0">{item.icon}</span>
                            <span className="truncate">{item.name}</span>
                        </button>
                    ))}
                </div>

                <div className="p-4 border-t border-[#ffffff10]">
                    <div className="flex items-center gap-3">
                        <div className="w-8 h-8 rounded-lg bg-[#10a37f] flex items-center justify-center font-bold text-[10px] text-white">
                            QA
                        </div>
                        <div className="overflow-hidden">
                            <div className="text-[12px] font-bold text-white uppercase">Lucio v1.1</div>
                        </div>
                    </div>
                </div>
            </motion.aside>

            {/* Main Content */}
            <main className="flex-1 flex flex-col relative bg-black">

                {/* Header */}
                <header className="h-16 flex items-center justify-between px-6 border-b border-[#ffffff10]">
                    <div className="flex items-center gap-4">
                        <button
                            onClick={() => setSidebarOpen(!sidebarOpen)}
                            className="p-2 hover:bg-[#2f2f2f] rounded-lg text-[#999] hover:text-white transition-all"
                        >
                            <Menu size={22} />
                        </button>
                        <h2 className="text-[16px] font-bold text-white tracking-tight">Ground Truth Reasoning</h2>
                    </div>

                    <button
                        onClick={() => fileInputRef.current.click()}
                        disabled={uploading}
                        className="flex items-center gap-2 px-5 py-2.5 rounded-xl text-[13px] font-bold bg-[#10a37f] hover:bg-[#0e8a6c] text-white shadow-lg transition-all disabled:opacity-50"
                    >
                        {uploading ? <Loader2 className="animate-spin" size={16} /> : <Upload size={16} />}
                        UPLOAD CONTEXT
                    </button>
                    <input type="file" multiple hidden ref={fileInputRef} onChange={handleUpload} accept=".pdf,.docx,.txt,.csv,.jpg,.jpeg,.png" />
                </header>

                {/* Messages */}
                <div className="flex-1 overflow-y-auto px-6 py-10 md:px-0 custom-scrollbar scroll-smooth">
                    <div className="max-w-3xl mx-auto flex flex-col gap-10 pb-40">

                        {messages.length === 0 ? (
                            <div className="mt-[15vh] flex flex-col items-center text-center px-4 animate-fade-in">
                                <div className="mb-8 p-6 rounded-full bg-[#10a37f10]">
                                    <Sparkles size={48} className="text-[#10a37f]" />
                                </div>
                                <h1 className="text-[36px] font-bold mb-12 text-white">What can I verify for you?</h1>

                                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 w-full max-w-2xl">
                                    {suggestions.map((q, i) => (
                                        <button
                                            key={i}
                                            onClick={() => handleAsk(null, q)}
                                            className="p-8 rounded-[24px] text-left border border-[#ffffff10] bg-[#080808] hover:bg-[#111] transition-all shadow-sm group hover:border-[#ffffff20]"
                                        >
                                            <div className="text-[16px] font-bold text-white leading-snug">{q}</div>
                                            <div className="mt-3 text-[12px] font-bold text-[#00ff88] opacity-60 group-hover:opacity-100 transition-opacity">Grounding request →</div>
                                        </button>
                                    ))}
                                </div>
                            </div>
                        ) : (
                            messages.map((m, idx) => (
                                <motion.div
                                    key={idx}
                                    initial={{ opacity: 0, y: 10 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    className={`flex gap-6 p-4 md:p-0 ${m.role === 'assistant' ? '' : 'justify-end'}`}
                                >
                                    {m.role === 'assistant' && (
                                        <div className="w-10 h-10 rounded-xl bg-[#10a37f] flex items-center justify-center shrink-0 mt-1 shadow-lg">
                                            <ShieldCheck size={22} className="text-white" />
                                        </div>
                                    )}
                                    <div className={`flex flex-col gap-3 ${m.role === 'user' ? 'max-w-[80%] items-end' : 'flex-1'}`}>
                                        <div className={`px-7 py-5 rounded-[32px] text-[17px] leading-[1.7] shadow-sm ${m.role === 'user'
                                            ? 'bg-[#111] text-white rounded-tr-none border border-[#ffffff08]'
                                            : 'text-[#fff] bg-transparent font-medium'
                                            } ${m.isError ? 'text-red-400 italic' : ''}`}>
                                            <div className="prose prose-invert whitespace-pre-wrap">{m.content}</div>
                                        </div>

                                        {m.role === 'assistant' && m.confidence !== undefined && (
                                            <div className="flex flex-col gap-3 mt-4 pt-4 border-t border-[#ffffff08]">
                                                <div className="flex flex-wrap gap-3">
                                                    <div className="px-3 py-1.5 rounded-lg bg-[#111] border border-[#ffffff10] flex items-center gap-2">
                                                        <Activity size={12} className="text-[#00ff88]" />
                                                        <span className="text-[11px] font-black text-[#999] uppercase tracking-widest">{(m.confidence * 100).toFixed(0)}% Confidence</span>
                                                    </div>
                                                    <div className="px-3 py-1.5 rounded-lg bg-[#111] border border-[#ffffff10] flex items-center gap-2 truncate max-w-[250px]">
                                                        <FileText size={12} className="text-[#007aff]" />
                                                        <span className="text-[11px] font-black text-[#999] uppercase tracking-widest truncate">{m.citations || 'Sources'}</span>
                                                    </div>
                                                </div>
                                                <div className="flex flex-wrap gap-2 text-[10px] font-bold text-[#555] uppercase tracking-[0.15em] px-1">
                                                    <span className="flex items-center gap-1.5">RETRIEVAL: <span className="text-[#888]">{((m.latency?.retrieval || 0) / 1000).toFixed(1)}s</span></span>
                                                    <span className="opacity-20">|</span>
                                                    <span className="flex items-center gap-1.5">INFERENCE: <span className="text-[#888]">{((m.latency?.inference || 0) / 1000).toFixed(1)}s</span></span>
                                                    <span className="opacity-20">|</span>
                                                    <span className="flex items-center gap-1.5">VALIDATION: <span className="text-[#888]">{((m.latency?.confidence || 0) / 1000).toFixed(1)}s</span></span>
                                                    <span className="opacity-20">|</span>
                                                    <span className="text-[#00ff88] font-black">TOTAL: {((m.latency?.total || 0) / 1000).toFixed(2)}s</span>
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                </motion.div>
                            ))
                        )}

                        {loading && (
                            <div className="flex gap-6 p-4 md:p-0">
                                <div className="w-10 h-10 rounded-xl bg-[#10a37f] flex items-center justify-center shrink-0 shadow-lg">
                                    <Loader2 size={24} className="text-white animate-spin" />
                                </div>
                                <div className="flex-1 space-y-3 pt-5">
                                    <div className="h-2.5 bg-[#333] rounded-full w-[90%] animate-pulse" />
                                    <div className="h-2.5 bg-[#333] rounded-full w-[70%] animate-pulse" />
                                </div>
                            </div>
                        )}

                        <div ref={chatEndRef} />
                    </div>
                </div>

                {/* Bottom Input */}
                <div className="absolute bottom-0 left-0 right-0 p-6 md:p-10 bg-gradient-to-t from-black via-black to-transparent pt-24">
                    <div className="max-w-3xl mx-auto relative group">

                        <AnimatePresence>
                            {msg.text && (
                                <motion.div
                                    initial={{ opacity: 0, y: 15 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    exit={{ opacity: 0, y: 15 }}
                                    className={`absolute -top-16 left-1/2 -translate-x-1/2 px-5 py-2.5 rounded-2xl border flex items-center gap-3 text-[13px] font-black uppercase shadow-2xl backdrop-blur-3xl ${msg.type === 'error' ? 'bg-[#ef444420] border-[#ef444440] text-[#ef4444]' : 'bg-[#00ff8820] border-[#00ff8840] text-[#00ff88]'
                                        }`}
                                >
                                    {msg.type === 'error' ? <AlertCircle size={16} /> : <CheckCircle2 size={16} />}
                                    {msg.text}
                                </motion.div>
                            )}
                        </AnimatePresence>

                        <div className="relative flex flex-col w-full bg-white border border-[#ffffff10] rounded-[36px] shadow-2xl overflow-hidden focus-within:border-[#ffffff20] transition-all p-4">
                            <textarea
                                rows="1"
                                value={question}
                                onChange={(e) => {
                                    setQuestion(e.target.value);
                                    e.target.style.height = 'auto';
                                    e.target.style.height = `${e.target.scrollHeight}px`;
                                }}
                                onKeyDown={(e) => {
                                    if (e.key === 'Enter' && !e.shiftKey) {
                                        e.preventDefault();
                                        handleAsk(e);
                                    }
                                }}
                                placeholder="Message Ground Truth Engine..."
                                className="w-full px-6 py-4 bg-transparent text-black placeholder-[#555] focus:outline-none text-[18px] font-medium resize-none max-h-60 overflow-y-auto custom-scrollbar border-none appearance-none"
                            />
                            <div className="flex items-center justify-between px-3 pb-2 pt-2 border-t border-[#ffffff05]">
                                <div className="text-[11px] text-[#444] font-bold uppercase tracking-[0.2em] pl-4">
                                    High Precision V1.1
                                </div>
                                <button
                                    type="button"
                                    onClick={handleAsk}
                                    disabled={loading || !question.trim()}
                                    className={`p-4 rounded-3xl transition-all shadow-lg ${loading || !question.trim() ? 'bg-[#111] text-[#333]' : 'bg-white text-black hover:bg-[#e0e0e0] transform active:scale-95'
                                        }`}
                                >
                                    <Send size={24} strokeWidth={3} />
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
            </main>

            <style dangerouslySetInnerHTML={{
                __html: `
                .custom-scrollbar::-webkit-scrollbar { width: 5px; }
                .custom-scrollbar::-webkit-scrollbar-track { background: transparent; }
                .custom-scrollbar::-webkit-scrollbar-thumb { background: #444; border-radius: 10px; }
                .custom-scrollbar::-webkit-scrollbar-thumb:hover { background: #555; }
                @keyframes fade-in { 
                    from { opacity: 0; transform: translateY(20px); } 
                    to { opacity: 1; transform: translateY(0); } 
                }
                .animate-fade-in { animation: fade-in 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
            `}} />
        </div>
    );
};

export default App;
