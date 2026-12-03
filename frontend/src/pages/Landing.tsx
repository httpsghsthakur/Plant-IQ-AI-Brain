import React from 'react';
import { motion } from 'motion/react';
import {
  Sprout, ArrowRight, Globe, Leaf, Menu, X, Smartphone,
  Database, Wifi, Package, CheckCircle2, Zap, ShieldCheck,
  TrendingUp, QrCode, Activity, BarChart3, Users, Code2,
  HeartPulse, Cpu, Cloud, Lock, Rocket, Star, Clock,
  MapPin, Phone, Mail, ChevronRight, Play, Award,
  Target, Layers, LineChart, Bot, Thermometer
} from 'lucide-react';
import { AnimatedCounter } from '../components/landing/AnimatedCounter';
import { useLiveStats } from '../hooks/useLiveStats';

interface LandingProps {
  onGetStarted: () => void;
  onNavigate: (page: string) => void;
  onCheckout?: (planName: string, price: string) => void;
}

// ─── Reusable Sub-Components ────────────────────────────────────────────────

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <span className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-50 text-emerald-700 rounded-full text-[10px] font-bold uppercase tracking-[0.24em] border border-emerald-100">
    <Zap className="w-3 h-3 fill-current" />
    {children}
  </span>
);

const FeatureCard = ({ icon: Icon, title, desc, delay }: { icon: any, title: string, desc: string, delay: number }) => (
  <motion.div
    initial={{ opacity: 0, y: 20 }}
    whileInView={{ opacity: 1, y: 0 }}
    viewport={{ once: true }}
    transition={{ delay, duration: 0.5 }}
    whileHover={{ y: -8, transition: { duration: 0.2 } }}
    className="group p-8 bg-white rounded-[2.5rem] border border-zinc-100 shadow-sm hover:shadow-2xl hover:shadow-emerald-900/5 transition-all relative overflow-hidden"
  >
    <div className="absolute top-0 right-0 w-32 h-32 bg-emerald-50 rounded-full -mr-16 -mt-16 opacity-0 group-hover:opacity-100 transition-opacity duration-500 blur-2xl" />
    <div className="w-14 h-14 bg-emerald-600 rounded-2xl flex items-center justify-center mb-8 shadow-xl shadow-emerald-600/20 relative z-10">
      <Icon className="w-7 h-7 text-white" />
    </div>
    <h3 className="text-2xl font-bold text-zinc-900 mb-3 tracking-tight relative z-10">{title}</h3>
    <p className="text-base text-zinc-500 leading-relaxed font-light relative z-10">{desc}</p>
  </motion.div>
);

const TestimonialCard = ({ quote, name, role, delay }: { quote: string, name: string, role: string, delay: number }) => (
  <motion.div
    initial={{ opacity: 0, y: 20 }}
    whileInView={{ opacity: 1, y: 0 }}
    viewport={{ once: true }}
    transition={{ delay, duration: 0.5 }}
    className="p-8 bg-white rounded-[2rem] border border-zinc-100 shadow-sm relative"
  >
    <div className="flex gap-1 mb-6">
      {[...Array(5)].map((_, i) => <Star key={i} className="w-4 h-4 fill-amber-400 text-amber-400" />)}
    </div>
    <p className="text-zinc-600 text-lg leading-relaxed mb-8 font-light italic">"{quote}"</p>
    <div className="flex items-center gap-4">
      <div className="w-12 h-12 rounded-full bg-emerald-100 flex items-center justify-center">
        <span className="text-emerald-700 font-bold text-sm">{name.split(' ').map(n => n[0]).join('')}</span>
      </div>
      <div>
        <p className="font-bold text-zinc-900 text-sm">{name}</p>
        <p className="text-zinc-400 text-xs font-medium">{role}</p>
      </div>
    </div>
  </motion.div>
);

const PricingCard = ({ name, price, desc, features, popular, onGetStarted }: {
  name: string, price: string, desc: string, features: string[], popular?: boolean, onGetStarted: () => void
}) => (
  <motion.div
    initial={{ opacity: 0, y: 20 }}
    whileInView={{ opacity: 1, y: 0 }}
    viewport={{ once: true }}
    className={`p-8 rounded-[2.5rem] border relative overflow-hidden flex flex-col ${popular
        ? 'bg-zinc-900 border-zinc-800 text-white shadow-2xl shadow-zinc-900/30 scale-105'
        : 'bg-white border-zinc-100 text-zinc-900'
      }`}
  >
    {popular && (
      <div className="absolute top-6 right-6">
        <span className="px-3 py-1 bg-emerald-500 text-white text-[10px] font-bold uppercase tracking-widest rounded-full">Most Popular</span>
      </div>
    )}
    <h3 className={`text-lg font-bold uppercase tracking-widest mb-2 ${popular ? 'text-emerald-400' : 'text-emerald-600'}`}>{name}</h3>
    <div className="flex items-end gap-1 mb-4">
      <span className="text-5xl font-black tracking-tight">{price}</span>
      {price !== 'Custom' && <span className={`text-sm font-medium mb-2 ${popular ? 'text-zinc-400' : 'text-zinc-400'}`}>/month</span>}
    </div>
    <p className={`text-sm mb-8 font-light ${popular ? 'text-zinc-400' : 'text-zinc-500'}`}>{desc}</p>
    <ul className="space-y-4 mb-10 flex-1">
      {features.map((f, i) => (
        <li key={i} className="flex items-start gap-3 text-sm">
          <CheckCircle2 className={`w-5 h-5 mt-0.5 shrink-0 ${popular ? 'text-emerald-400' : 'text-emerald-600'}`} />
          <span className={`font-medium ${popular ? 'text-zinc-300' : 'text-zinc-600'}`}>{f}</span>
        </li>
      ))}
    </ul>
    <button
      onClick={onGetStarted}
      className={`w-full py-4 rounded-2xl text-sm font-bold transition-all ${popular
          ? 'bg-emerald-500 text-white hover:bg-emerald-400 shadow-xl shadow-emerald-500/20'
          : 'bg-zinc-100 text-zinc-900 hover:bg-zinc-200'
        }`}
    >
      Get Started
    </button>
  </motion.div>
);

const IntegrationBadge = ({ icon: Icon, name, delay }: { icon: any, name: string, delay: number }) => (
  <motion.div
    initial={{ opacity: 0, scale: 0.8 }}
    whileInView={{ opacity: 1, scale: 1 }}
    viewport={{ once: true }}
    transition={{ delay, duration: 0.4 }}
    className="flex items-center gap-3 px-5 py-3 bg-white rounded-2xl border border-zinc-100 shadow-sm hover:shadow-md transition-shadow"
  >
    <div className="w-10 h-10 bg-zinc-50 rounded-xl flex items-center justify-center">
      <Icon className="w-5 h-5 text-zinc-600" />
    </div>
    <span className="text-sm font-bold text-zinc-700">{name}</span>
  </motion.div>
);

// ─── Main Landing Component ─────────────────────────────────────────────────

export default function Landing({ onGetStarted, onNavigate, onCheckout }: LandingProps) {
  const [isMobileMenuOpen, setIsMobileMenuOpen] = React.useState(false);
  const { stats, loading } = useLiveStats();

  const navLinks = ['Features', 'How It Works', 'Testimonials'];

  const scrollTo = (id: string) => {
    setIsMobileMenuOpen(false);
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-white font-sans selection:bg-emerald-100 selection:text-emerald-900 overflow-x-hidden">

      {/* ═══════════════════════ NAVIGATION ═══════════════════════ */}
      <nav className="fixed top-0 w-full z-50 bg-white/80 backdrop-blur-xl border-b border-zinc-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-20 flex items-center justify-between gap-4">
          <motion.div initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} className="flex items-center gap-3">
            <div className="bg-emerald-600 p-2.5 rounded-2xl shadow-lg shadow-emerald-600/20">
              <Sprout className="w-6 h-6 text-white" />
            </div>
            <span className="text-xl sm:text-2xl font-black tracking-tighter text-zinc-900">PLANT<span className="text-emerald-600">IQ</span></span>
          </motion.div>

          <div className="hidden lg:flex items-center gap-8">
            {navLinks.map((item, i) => (
              <motion.button
                key={item}
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.05 }}
                onClick={() => scrollTo(item.toLowerCase().replace(/\s+/g, '-'))}
                className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase"
              >
                {item}
              </motion.button>
            ))}
            <motion.button initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.15 }} onClick={() => onNavigate('about')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">About</motion.button>
            <motion.button initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }} onClick={() => onNavigate('pricing')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Pricing</motion.button>
            <motion.button initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25 }} onClick={() => onNavigate('contact')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Contact</motion.button>
          </div>

          <motion.div initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} className="hidden md:flex items-center gap-3">
            <button onClick={onGetStarted} className="text-sm font-bold text-zinc-600 hover:text-emerald-600 transition-colors px-5 py-2.5 rounded-xl hover:bg-zinc-50">
              Login
            </button>
            <button onClick={() => onNavigate('pricing')} className="bg-zinc-900 text-white px-6 py-2.5 rounded-xl text-sm font-bold hover:bg-emerald-600 transition-all shadow-lg shadow-zinc-900/10 active:scale-95">
              Start Free Trial
            </button>
          </motion.div>

          <button className="lg:hidden p-3 bg-zinc-50 rounded-xl text-zinc-600" onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)}>
            {isMobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {isMobileMenuOpen && (
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="lg:hidden bg-white border-b border-zinc-100 px-4 py-6">
            <div className="flex flex-col gap-4">
              {navLinks.map(item => (
                <button key={item} onClick={() => scrollTo(item.toLowerCase().replace(/\s+/g, '-'))} className="text-left text-base font-bold text-zinc-900 py-2">{item}</button>
              ))}
              <button onClick={() => { setIsMobileMenuOpen(false); onNavigate('about'); }} className="text-left text-base font-bold text-zinc-900 py-2">About</button>
              <button onClick={() => { setIsMobileMenuOpen(false); onNavigate('pricing'); }} className="text-left text-base font-bold text-zinc-900 py-2">Pricing</button>
              <button onClick={() => { setIsMobileMenuOpen(false); onNavigate('contact'); }} className="text-left text-base font-bold text-zinc-900 py-2">Contact</button>
              <div className="flex flex-col gap-2 pt-4 border-t border-zinc-100">
                <button onClick={onGetStarted} className="text-center text-sm font-bold py-3 rounded-xl bg-zinc-50">Login</button>
                <button onClick={() => onNavigate('pricing')} className="text-center bg-emerald-600 text-white py-3 rounded-xl text-sm font-bold shadow-lg">Start Free Trial</button>
              </div>
            </div>
          </motion.div>
        )}
      </nav>

      {/* ═══════════════════════ HERO ═══════════════════════ */}
      <section className="relative pt-32 sm:pt-40 pb-16 sm:pb-20 px-4 sm:px-6 flex flex-col items-center justify-center min-h-[92vh]">
        <div className="absolute inset-0 -z-10 overflow-hidden">
          <motion.div animate={{ scale: [1, 1.2, 1], rotate: [0, 90, 0], x: [0, 100, 0], y: [0, -50, 0] }} transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
            className="absolute top-1/4 -left-20 w-[600px] h-[600px] bg-emerald-50 rounded-full blur-[120px] opacity-60" />
          <motion.div animate={{ scale: [1.2, 1, 1.2], rotate: [90, 0, 90], x: [0, -100, 0], y: [0, 50, 0] }} transition={{ duration: 25, repeat: Infinity, ease: "linear" }}
            className="absolute bottom-1/4 -right-20 w-[600px] h-[600px] bg-zinc-100 rounded-full blur-[120px] opacity-60" />
        </div>

        <div className="max-w-7xl mx-auto text-center relative z-10 w-full">
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
            <SectionLabel>AI-Powered Nursery Management Platform</SectionLabel>
          </motion.div>

          <motion.h1 initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
            className="text-4xl sm:text-6xl md:text-[8vw] font-black tracking-tight text-zinc-900 mt-8 mb-6 leading-[0.9] uppercase">
            Cultivate <br />
            <span className="text-emerald-600">Intelligence.</span>
          </motion.h1>

          <motion.p initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
            className="max-w-2xl mx-auto text-zinc-500 text-lg md:text-2xl mb-10 font-light leading-relaxed">
            The world's first AI-driven platform for smart nursery management.
            Real-time monitoring. Predictive analytics. Zero guesswork.
          </motion.p>

          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }}
            className="flex flex-col sm:flex-row items-stretch sm:items-center justify-center gap-4 sm:gap-5">
            <button onClick={() => onNavigate('pricing')}
              className="bg-zinc-900 text-white px-10 py-5 rounded-2xl text-lg font-bold hover:bg-emerald-600 transition-all shadow-2xl shadow-zinc-900/20 flex items-center justify-center gap-3 group">
              Launch Platform
              <ArrowRight className="w-5 h-5 group-hover:translate-x-2 transition-transform" />
            </button>
            <button onClick={() => scrollTo('how-it-works')}
              className="bg-white text-zinc-900 border-2 border-zinc-100 px-10 py-5 rounded-2xl text-lg font-bold hover:bg-zinc-50 transition-all flex items-center justify-center gap-3">
              <Play className="w-5 h-5" /> See How It Works
            </button>
          </motion.div>
        </div>

        {/* Live Stats Bar */}
        <div className="mt-16 sm:mt-20 grid grid-cols-2 md:grid-cols-4 gap-4 max-w-4xl mx-auto w-full">
          {[
            { label: 'Active Nurseries', value: stats.totalNurseries, fallback: 120 },
            { label: 'Plants Tracked', value: stats.totalPlants, fallback: 2400000 },
            { label: 'Team Members', value: stats.totalWorkers + stats.totalUsers, fallback: 850 },
            { label: 'Growth Zones', value: stats.totalZones, fallback: 340 },
          ].map((item, i) => (
            <motion.div key={item.label}
              initial={{ opacity: 0, scale: 0.9 }}
              whileInView={{ opacity: 1, scale: 1 }}
              viewport={{ once: true }}
              transition={{ delay: 0.4 + i * 0.1, duration: 0.5 }}
              className="flex flex-col items-center justify-center p-5 bg-zinc-50 rounded-3xl border border-zinc-100 relative overflow-hidden group hover:border-emerald-100 transition-colors"
            >
              {!loading && item.value > 0 && (
                <div className="absolute top-2 right-3">
                  <span className="flex h-2 w-2 rounded-full bg-emerald-500 animate-pulse" title="Live data" />
                </div>
              )}
              <span className="text-3xl sm:text-4xl font-bold text-emerald-600 mb-1">
                {loading ? '—' : (
                  <AnimatedCounter
                    end={item.value > 0 ? item.value : item.fallback}
                    suffix={item.value > 0 ? '' : '+'}
                    className="text-3xl sm:text-4xl font-bold text-emerald-600"
                  />
                )}
              </span>
              <span className="text-[10px] uppercase tracking-widest font-bold text-zinc-400">{item.label}</span>
            </motion.div>
          ))}
        </div>
      </section>

      {/* ═══════════════════════ TRUSTED BY / LOGOS ═══════════════════════ */}
      <section className="py-12 px-4 border-y border-zinc-50">
        <div className="max-w-5xl mx-auto">
          <p className="text-center text-[10px] font-bold uppercase tracking-[0.3em] text-zinc-300 mb-8">Powered by Industry-Leading Technology</p>
          <div className="flex flex-wrap items-center justify-center gap-6 sm:gap-10">
            {[
              { icon: Cloud, name: 'Cloud Native' },
              { icon: Bot, name: 'AI / ML Engine' },
              { icon: Cpu, name: 'Edge IoT' },
              { icon: Lock, name: 'Enterprise Security' },
              { icon: Database, name: 'Real-time DB' },
              { icon: LineChart, name: 'Advanced Analytics' },
            ].map((item, i) => (
              <IntegrationBadge key={item.name} icon={item.icon} name={item.name} delay={i * 0.08} />
            ))}
          </div>
        </div>
      </section>

      {/* ═══════════════════════ FEATURES ═══════════════════════ */}
      <section id="features" className="py-24 sm:py-32 px-4 sm:px-6 bg-zinc-50 relative overflow-hidden">
        <div className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-zinc-200 to-transparent" />
        <div className="max-w-7xl mx-auto">
          <div className="flex flex-col md:flex-row md:items-end justify-between mb-16 gap-8">
            <div className="max-w-2xl">
              <SectionLabel>Core Capabilities</SectionLabel>
              <h2 className="text-4xl sm:text-6xl font-black text-zinc-900 tracking-tighter uppercase leading-none mt-6">
                Engineered for <br />
                <span className="text-zinc-300">Precision.</span>
              </h2>
            </div>
            <p className="text-zinc-500 text-lg max-w-sm font-light">
              A complete digital infrastructure that replaces traditional methods with intelligent automation.
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            <FeatureCard icon={QrCode} title="Immutable Traceability" desc="Every plant receives a unique cryptographic identity, ensuring 100% provenance tracking from seed to delivery." delay={0.1} />
            <FeatureCard icon={Activity} title="Biometric Monitoring" desc="Advanced sensors track physiological health, soil moisture, and nutrient levels in real-time with zero latency." delay={0.15} />
            <FeatureCard icon={ShieldCheck} title="AI Disease Detection" desc="Computer vision models identify early signs of stress or disease before they become visible to the human eye." delay={0.2} />
            <FeatureCard icon={TrendingUp} title="Predictive Analytics" desc="Machine learning algorithms forecast harvest dates and yield quality based on historical and environmental data." delay={0.25} />
            <FeatureCard icon={Users} title="Workforce Synergy" desc="Optimized task allocation and automated payroll processing for a highly efficient and motivated field team." delay={0.3} />
            <FeatureCard icon={Package} title="Dynamic Inventory" desc="Real-time stock management with automated reordering and stage-based tracking for maximum operational efficiency." delay={0.35} />
          </div>
        </div>
      </section>

      {/* ═══════════════════════ HOW IT WORKS ═══════════════════════ */}
      <section id="how-it-works" className="py-24 sm:py-32 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-20">
            <SectionLabel>Simple 4-Step Process</SectionLabel>
            <h2 className="text-4xl sm:text-6xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-4">The Workflow.</h2>
            <div className="w-24 h-2 bg-emerald-600 mx-auto rounded-full" />
          </div>

          <div className="space-y-24">
            {[
              { step: '01', title: 'Digital Onboarding', desc: 'Map your entire nursery infrastructure into our digital twin environment. Define zones, varieties, and staff roles in minutes.', icon: Globe },
              { step: '02', title: 'Hardware Integration', desc: 'Deploy our plug-and-play IoT sensors and RFID tagging system. Everything connects via mesh network—no complex wiring.', icon: Wifi },
              { step: '03', title: 'Data Harvesting', desc: 'Our platform collects millions of data points, creating a comprehensive health profile for every individual plant in real-time.', icon: Database },
              { step: '04', title: 'Intelligent Scaling', desc: 'Receive actionable AI insights and automated alerts. Optimize resources and watch your nursery\'s efficiency skyrocket.', icon: BarChart3 },
            ].map((item, i) => (
              <motion.div key={i}
                initial={{ opacity: 0, x: i % 2 === 0 ? -50 : 50 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true, margin: '-100px' }}
                className={`flex flex-col ${i % 2 === 0 ? 'md:flex-row' : 'md:flex-row-reverse'} items-start md:items-center gap-8 md:gap-24`}
              >
                <div className="flex-1">
                  <span className="text-7xl sm:text-[10rem] font-black text-zinc-100/80 leading-none select-none">{item.step}</span>
                </div>
                <div className="flex-1 space-y-6">
                  <div className="w-16 h-16 bg-emerald-600 rounded-2xl flex items-center justify-center shadow-xl shadow-emerald-600/20">
                    <item.icon className="w-8 h-8 text-white" />
                  </div>
                  <h3 className="text-3xl sm:text-4xl font-bold text-zinc-900 tracking-tight">{item.title}</h3>
                  <p className="text-lg text-zinc-500 font-light leading-relaxed">{item.desc}</p>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* ═══════════════════════ LIVE DASHBOARD PREVIEW ═══════════════════════ */}
      <section className="py-24 sm:py-32 px-4 sm:px-6 bg-zinc-900 text-white relative overflow-hidden">
        <div className="absolute top-0 right-0 w-[600px] h-[600px] bg-emerald-600 rounded-full -mr-64 -mt-64 opacity-10 blur-[150px]" />
        <div className="max-w-7xl mx-auto relative z-10">
          <div className="flex flex-col lg:flex-row items-center gap-16">
            <div className="flex-1 space-y-8">
              <SectionLabel>Live Platform Metrics</SectionLabel>
              <h2 className="text-4xl sm:text-6xl font-black tracking-tighter uppercase leading-none mt-4">
                Real-Time <br />
                <span className="text-emerald-400">Intelligence.</span>
              </h2>
              <p className="text-zinc-400 text-lg font-light leading-relaxed max-w-md">
                Your nursery data is continuously analyzed by our AI engine. Every metric below is pulled live from your database, updated every 30 seconds.
              </p>
            </div>
            <div className="flex-1 w-full">
              <div className="grid grid-cols-2 gap-4">
                {[
                  { label: 'Nurseries', value: stats.totalNurseries, icon: Sprout, color: 'emerald' },
                  { label: 'Plants', value: stats.totalPlants, icon: Leaf, color: 'green' },
                  { label: 'Workers', value: stats.totalWorkers, icon: Users, color: 'teal' },
                  { label: 'Zones', value: stats.totalZones, icon: MapPin, color: 'cyan' },
                  { label: 'Users', value: stats.totalUsers, icon: Globe, color: 'blue' },
                  { label: 'Sensors', value: stats.activeSensors, icon: Thermometer, color: 'violet' },
                ].map((item, i) => (
                  <motion.div key={item.label}
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    viewport={{ once: true }}
                    transition={{ delay: i * 0.1 }}
                    className="p-6 bg-zinc-800/50 rounded-2xl border border-zinc-700/50 backdrop-blur-sm hover:border-emerald-500/30 transition-colors group"
                  >
                    <div className="flex items-center justify-between mb-4">
                      <item.icon className="w-5 h-5 text-zinc-500 group-hover:text-emerald-400 transition-colors" />
                      <span className="flex h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                    </div>
                    <div className="text-3xl font-black text-white mb-1">
                      {loading ? '—' : (
                        <AnimatedCounter end={item.value} className="text-3xl font-black text-white" />
                      )}
                    </div>
                    <div className="text-[10px] uppercase tracking-widest font-bold text-zinc-500">{item.label}</div>
                  </motion.div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ═══════════════════════ PRICING ═══════════════════════ */}
      <section id="pricing" className="py-24 sm:py-32 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-16">
            <SectionLabel>Transparent Pricing</SectionLabel>
            <h2 className="text-4xl sm:text-6xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-4">
              Plans That <span className="text-zinc-300">Scale.</span>
            </h2>
            <p className="text-zinc-500 text-lg font-light max-w-xl mx-auto">Every plan includes a 10-day free trial. No contracts. Start free and upgrade when you're ready.</p>
          </div>

          <div className="grid md:grid-cols-3 gap-6 max-w-5xl mx-auto items-start">
            <PricingCard
              name="Growth"
              price="₹1,499"
              desc="For small nurseries starting their digital transformation journey."
              features={['Up to 2,000 plants', '3 nursery zones', 'Basic analytics dashboard', 'QR traceability', 'Email support', '5 team members']}
              onGetStarted={() => onCheckout ? onCheckout('Growth', '₹1,499') : onNavigate('checkout')}
            />
            <PricingCard
              name="Professional"
              price="₹4,999"
              desc="For growing nurseries that need AI insights and full IoT integration."
              features={['Unlimited plants', 'Unlimited zones', 'AI disease detection', 'IoT sensor support', 'Predictive analytics', 'Priority support', '25 team members', 'Custom reports']}
              popular
              onGetStarted={() => onCheckout ? onCheckout('Professional', '₹4,999') : onNavigate('checkout')}
            />
            <PricingCard
              name="Enterprise"
              price="Custom"
              desc="Tailored solutions for large-scale multi-site nursery operations."
              features={['Everything in Pro', 'Multi-nursery management', 'Dedicated account manager', 'Custom AI model training', 'On-premise deployment option', 'SLA guarantee', 'Unlimited team members', 'White-label option']}
              onGetStarted={() => onNavigate('contact')}
            />
          </div>
          <div className="flex justify-center mt-12">
            <button onClick={() => onNavigate('pricing')} className="bg-white border-2 border-zinc-100 text-zinc-900 px-8 py-4 rounded-2xl text-[11px] font-bold hover:bg-zinc-50 transition-all tracking-widest uppercase">
              View Full Pricing & FAQs
            </button>
          </div>
        </div>
      </section>

      {/* ═══════════════════════ TESTIMONIALS ═══════════════════════ */}
      <section id="testimonials" className="py-24 sm:py-32 px-4 sm:px-6 bg-zinc-50">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-16">
            <SectionLabel>Customer Stories</SectionLabel>
            <h2 className="text-4xl sm:text-6xl font-black text-zinc-900 tracking-tighter uppercase mt-6">
              Trusted by <span className="text-emerald-600">Leaders.</span>
            </h2>
          </div>

          <div className="grid md:grid-cols-3 gap-6">
            <TestimonialCard
              quote="PlantIQ transformed our operations overnight. We reduced plant mortality by 35% in the first quarter using their AI disease detection."
              name="Rajesh Kumar"
              role="Owner, Himalayan Walnut Farms"
              delay={0.1}
            />
            <TestimonialCard
              quote="The real-time IoT monitoring gives us visibility we never had before. We can respond to environmental changes instantly instead of discovering problems days later."
              name="Dr. Priya Sharma"
              role="Agricultural Scientist, SKUAST"
              delay={0.2}
            />
            <TestimonialCard
              quote="Managing 15 workers across 4 zones used to be a nightmare. PlantIQ's workforce module automated our entire payroll and task management system."
              name="Mohammad Farooq"
              role="Manager, Kashmir Green Nurseries"
              delay={0.3}
            />
          </div>
        </div>
      </section>

      {/* ═══════════════════════ CONTACT ═══════════════════════ */}
      <section id="contact" className="py-24 sm:py-32 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto">
          <div className="grid lg:grid-cols-2 gap-16 items-center">
            <div>
              <SectionLabel>Get In Touch</SectionLabel>
              <h2 className="text-4xl sm:text-6xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-6 leading-none">
                Ready to <br />
                <span className="text-emerald-600">Transform?</span>
              </h2>
              <p className="text-zinc-500 text-lg font-light leading-relaxed mb-10 max-w-md">
                Join the elite nurseries using PlantIQ to redefine the future of walnut cultivation. Schedule a demo or start your free trial today.
              </p>

              <div className="space-y-6">
                {[
                  { icon: Mail, label: 'Email', value: 'hello@plantiq.io' },
                  { icon: Phone, label: 'Phone', value: '+91 1234-567-890' },
                  { icon: MapPin, label: 'Office', value: 'Kishtwar, J&K, India' },
                  { icon: Clock, label: 'Hours', value: 'Mon — Sat, 9am to 6pm IST' },
                ].map((item, i) => (
                  <div key={i} className="flex items-center gap-4 group">
                    <div className="w-12 h-12 bg-zinc-50 rounded-xl flex items-center justify-center group-hover:bg-emerald-50 transition-colors">
                      <item.icon className="w-5 h-5 text-zinc-400 group-hover:text-emerald-600 transition-colors" />
                    </div>
                    <div>
                      <p className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest">{item.label}</p>
                      <p className="text-sm font-bold text-zinc-900">{item.value}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              whileInView={{ opacity: 1, scale: 1 }}
              viewport={{ once: true }}
              className="bg-zinc-900 rounded-[3rem] p-8 sm:p-12 text-center relative overflow-hidden"
            >
              <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-600 rounded-full -mr-48 -mt-48 opacity-20 blur-[100px]" />
              <div className="relative z-10">
                <h3 className="text-3xl font-black text-white tracking-tighter uppercase mb-4">Start Free Trial</h3>
                <p className="text-zinc-400 font-light mb-8">No credit card required. Full access for 14 days.</p>
                <div className="space-y-4">
                  <button onClick={() => onNavigate('pricing')} className="w-full bg-emerald-500 text-white py-4 rounded-2xl text-sm font-bold hover:bg-emerald-400 transition-all shadow-xl shadow-emerald-500/20">
                    Get Started Now — It's Free
                  </button>
                  <button onClick={() => onNavigate('contact')} className="w-full bg-transparent text-white border border-zinc-700 py-4 rounded-2xl text-sm font-bold hover:bg-zinc-800 transition-all">
                    Schedule a Live Demo
                  </button>
                </div>
                <p className="text-zinc-500 text-xs mt-6 font-medium">
                  <Lock className="w-3 h-3 inline mr-1" />
                  SSL encrypted · SOC 2 compliant
                </p>
              </div>
            </motion.div>
          </div>
        </div>
      </section>

      {/* ═══════════════════════ FOOTER ═══════════════════════ */}
      <footer className="py-20 px-4 sm:px-6 bg-white border-t border-zinc-100">
        <div className="max-w-7xl mx-auto">
          <div className="grid grid-cols-2 sm:grid-cols-2 md:grid-cols-5 gap-10 mb-16">
            <div className="col-span-2 md:col-span-2">
              <div className="flex items-center gap-3 mb-6">
                <div className="bg-emerald-600 p-2 rounded-xl">
                  <Sprout className="w-5 h-5 text-white" />
                </div>
                <span className="text-xl font-black tracking-tighter text-zinc-900 uppercase">PLANT<span className="text-emerald-600">IQ</span></span>
              </div>
              <p className="text-zinc-500 text-sm font-light leading-relaxed max-w-xs mb-6">
                The definitive AI-powered platform for smart nursery management, plant traceability, and agricultural intelligence.
              </p>
              <div className="flex gap-3">
                {[Globe, Smartphone, Leaf].map((Icon, i) => (
                  <div key={i} className="w-10 h-10 bg-zinc-50 rounded-xl flex items-center justify-center text-zinc-400 hover:text-emerald-600 hover:bg-emerald-50 transition-all cursor-pointer">
                    <Icon className="w-5 h-5" />
                  </div>
                ))}
              </div>
            </div>

            {[
              { title: 'Platform', links: [{ label: 'Traceability', action: () => onNavigate('landing') }, { label: 'IoT Sensors', action: () => onNavigate('landing') }, { label: 'AI Detection', action: () => onNavigate('landing') }] },
              { title: 'Company', links: [{ label: 'About Us', action: () => onNavigate('about') }, { label: 'Contact', action: () => onNavigate('contact') }, { label: 'Pricing', action: () => onNavigate('pricing') }] },
            ].map(col => (
              <div key={col.title}>
                <h4 className="text-[11px] font-bold text-zinc-900 uppercase tracking-widest mb-5">{col.title}</h4>
                <ul className="space-y-3">
                  {col.links.map(link => (
                    <li key={link.label}><button onClick={link.action} className="text-sm text-zinc-400 hover:text-emerald-600 transition-colors font-medium">{link.label}</button></li>
                  ))}
                </ul>
              </div>
            ))}
          </div>

          <div className="pt-10 border-t border-zinc-100 flex flex-col md:flex-row justify-between items-center gap-4">
            <p className="text-zinc-400 text-[11px] font-medium uppercase tracking-widest">
              © {new Date().getFullYear()} PlantIQ Systems Pvt. Ltd. All rights reserved.
            </p>
            <div className="flex gap-8 text-[11px] font-bold text-zinc-400 uppercase tracking-widest">
              <span className="hover:text-zinc-900 transition-colors cursor-pointer">Terms</span>
              <span className="hover:text-zinc-900 transition-colors cursor-pointer">Privacy</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
