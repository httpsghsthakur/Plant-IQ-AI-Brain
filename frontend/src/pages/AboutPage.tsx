import React from 'react';
import { motion } from 'motion/react';
import {
  Sprout, Zap, Users, Target, Award, Globe, Leaf,
  Cpu, ShieldCheck, Heart, Rocket, MapPin, GraduationCap,
  Briefcase, Code2, TreePine
} from 'lucide-react';
import { useLiveStats } from '../hooks/useLiveStats';
import { AnimatedCounter } from '../components/landing/AnimatedCounter';

interface AboutPageProps {
  onGetStarted: () => void;
  onNavigate: (page: string) => void;
}

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <span className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-50 text-emerald-700 rounded-full text-[10px] font-bold uppercase tracking-[0.24em] border border-emerald-100">
    <Zap className="w-3 h-3 fill-current" />
    {children}
  </span>
);

const values = [
  { icon: Target, title: 'Precision First', desc: 'Every feature is engineered for measurable agricultural impact, not vanity metrics.' },
  { icon: Heart, title: 'Farmer-Centric', desc: 'Built alongside real nursery operators. Every decision passes through the lens of field usability.' },
  { icon: ShieldCheck, title: 'Data Integrity', desc: 'Immutable traceability and enterprise-grade security protect every data point in the system.' },
  { icon: Rocket, title: 'Continuous Innovation', desc: 'Our AI models are retrained monthly with fresh field data to improve predictions constantly.' },
];

const team = [
  { name: 'Ghanshyam Thakur', role: 'Founder & CEO', icon: Code2, desc: 'Full-stack architect with deep expertise in AI, IoT, and enterprise systems.' },
  { name: 'Naman Sen', role: 'Co-Owner & Head of IoT', icon: Cpu, desc: 'IoT electronics specialist focusing on hardware integration, sensors, and agricultural supply chains.' },
  { name: 'Rohan Sen', role: 'Co-Owner', icon: Target, desc: 'Operations leader focusing on technology adoption and client success.' },
];

const milestones = [
  { year: '2023', title: 'Idea Born', desc: 'Identified the critical gap in walnut nursery digitization in Kashmir.' },
  { year: '2024', title: 'Platform Launch', desc: 'First beta deployed with 3 partner nurseries. 500+ plants tracked.' },
  { year: '2024', title: 'AI Engine v1', desc: 'Deployed disease detection and predictive analytics models.' },
  { year: '2025', title: 'Scale Phase', desc: 'Expanded to multi-nursery support with IoT integration and worker management.' },
  { year: '2026', title: 'Enterprise Ready', desc: 'Full enterprise platform with custom AI training and white-label capabilities.' },
];

export default function AboutPage({ onGetStarted, onNavigate }: AboutPageProps) {
  const { stats, loading } = useLiveStats();

  return (
    <div className="min-h-screen bg-white font-sans">
      {/* Nav */}
      <nav className="fixed top-0 w-full z-50 bg-white/80 backdrop-blur-xl border-b border-zinc-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-20 flex items-center justify-between">
          <button onClick={() => onNavigate('landing')} className="flex items-center gap-3">
            <div className="bg-emerald-600 p-2.5 rounded-2xl shadow-lg shadow-emerald-600/20">
              <Sprout className="w-6 h-6 text-white" />
            </div>
            <span className="text-xl font-black tracking-tighter text-zinc-900">PLANT<span className="text-emerald-600">IQ</span></span>
          </button>
          <div className="hidden md:flex items-center gap-8">
            <button onClick={() => onNavigate('landing')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Home</button>
            <span className="text-[11px] font-bold text-emerald-600 tracking-widest uppercase">About</span>
            <button onClick={() => onNavigate('pricing')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Pricing</button>
            <button onClick={() => onNavigate('contact')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Contact</button>
          </div>
          <button onClick={() => onNavigate('pricing')} className="bg-zinc-900 text-white px-6 py-2.5 rounded-xl text-sm font-bold hover:bg-emerald-600 transition-all">
            Start Free Trial
          </button>
        </div>
      </nav>

      {/* Hero */}
      <section className="pt-32 sm:pt-40 pb-20 px-4 sm:px-6 relative overflow-hidden">
        <div className="absolute inset-0 -z-10">
          <div className="absolute top-0 left-1/4 w-[500px] h-[500px] bg-emerald-50 rounded-full blur-[120px] opacity-50" />
        </div>
        <div className="max-w-5xl mx-auto text-center">
          <SectionLabel>Our Story</SectionLabel>
          <h1 className="text-4xl sm:text-6xl md:text-7xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-6 leading-none">
            Growing the Future <br/>
            <span className="text-emerald-600">of Agriculture.</span>
          </h1>
          <p className="text-zinc-500 text-lg sm:text-xl font-light max-w-2xl mx-auto leading-relaxed">
            PlantIQ was born from a simple observation: the world's nurseries deserve the same technological
            intelligence that powers modern factories. We're here to make that a reality.
          </p>
        </div>
      </section>

      {/* Mission */}
      <section className="py-20 px-4 sm:px-6 bg-zinc-50">
        <div className="max-w-7xl mx-auto grid lg:grid-cols-2 gap-16 items-center">
          <div>
            <SectionLabel>Our Mission</SectionLabel>
            <h2 className="text-3xl sm:text-5xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-6 leading-none">
              Democratize <br/><span className="text-zinc-300">Agricultural AI.</span>
            </h2>
            <p className="text-zinc-500 text-lg font-light leading-relaxed mb-8">
              We believe every nursery—regardless of size—should have access to the same cutting-edge AI, IoT, and data
              analytics tools used by the world's largest agricultural corporations. PlantIQ levels the playing field.
            </p>
            <div className="grid grid-cols-2 gap-4">
              {[
                { label: 'Nurseries Served', value: stats.totalNurseries, fallback: 120 },
                { label: 'Plants Monitored', value: stats.totalPlants, fallback: 240000 },
                { label: 'Team Members', value: stats.totalWorkers + stats.totalUsers, fallback: 850 },
                { label: 'Growth Zones', value: stats.totalZones, fallback: 340 },
              ].map((item, i) => (
                <div key={i} className="p-4 bg-white rounded-2xl border border-zinc-100 text-center">
                  <div className="text-2xl font-black text-emerald-600 mb-1">
                    {loading ? '—' : (
                      <AnimatedCounter 
                        end={item.value > 0 ? item.value : item.fallback} 
                        suffix={item.value > 0 ? '' : '+'}
                        className="text-2xl font-black text-emerald-600" 
                      />
                    )}
                  </div>
                  <div className="text-[10px] uppercase tracking-widest font-bold text-zinc-400">{item.label}</div>
                </div>
              ))}
            </div>
          </div>
          <div className="bg-zinc-900 rounded-[3rem] p-10 sm:p-14 relative overflow-hidden">
            <div className="absolute top-0 right-0 w-64 h-64 bg-emerald-600 rounded-full -mr-32 -mt-32 opacity-20 blur-[80px]" />
            <div className="relative z-10 space-y-10">
              <TreePine className="w-16 h-16 text-emerald-400" />
              <blockquote className="text-white text-2xl sm:text-3xl font-bold tracking-tight leading-tight">
                "We don't just digitize nurseries—we give them a brain."
              </blockquote>
              <div>
                <p className="text-emerald-400 font-bold">Ghanshyam Thakur</p>
                <p className="text-zinc-500 text-sm">Founder & CEO, PlantIQ</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Values */}
      <section className="py-24 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-16">
            <SectionLabel>What Drives Us</SectionLabel>
            <h2 className="text-3xl sm:text-5xl font-black text-zinc-900 tracking-tighter uppercase mt-6 leading-none">
              Core <span className="text-emerald-600">Values.</span>
            </h2>
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6">
            {values.map((v, i) => (
              <motion.div key={i}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="p-8 bg-white rounded-[2rem] border border-zinc-100 hover:shadow-xl hover:shadow-emerald-900/5 transition-all group"
              >
                <div className="w-14 h-14 bg-emerald-100 rounded-2xl flex items-center justify-center mb-6 group-hover:bg-emerald-600 transition-colors">
                  <v.icon className="w-7 h-7 text-emerald-600 group-hover:text-white transition-colors" />
                </div>
                <h3 className="text-xl font-bold text-zinc-900 mb-2 tracking-tight">{v.title}</h3>
                <p className="text-sm text-zinc-500 font-light leading-relaxed">{v.desc}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Team */}
      <section className="py-24 px-4 sm:px-6 bg-zinc-50">
        <div className="max-w-7xl mx-auto">
          <div className="text-center mb-16">
            <SectionLabel>The People Behind PlantIQ</SectionLabel>
            <h2 className="text-3xl sm:text-5xl font-black text-zinc-900 tracking-tighter uppercase mt-6 leading-none">
              Leadership <span className="text-zinc-300">Team.</span>
            </h2>
          </div>
          <div className="grid sm:grid-cols-3 lg:grid-cols-3 gap-6 max-w-5xl mx-auto">
            {team.map((member, i) => (
              <motion.div key={i}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="p-8 bg-white rounded-[2rem] border border-zinc-100 text-center hover:shadow-lg transition-shadow"
              >
                <div className="w-20 h-20 bg-emerald-100 rounded-full flex items-center justify-center mx-auto mb-6">
                  <member.icon className="w-9 h-9 text-emerald-600" />
                </div>
                <h3 className="text-lg font-bold text-zinc-900 mb-1">{member.name}</h3>
                <p className="text-emerald-600 text-xs font-bold uppercase tracking-widest mb-3">{member.role}</p>
                <p className="text-sm text-zinc-500 font-light">{member.desc}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Timeline */}
      <section className="py-24 px-4 sm:px-6">
        <div className="max-w-4xl mx-auto">
          <div className="text-center mb-16">
            <SectionLabel>Our Journey</SectionLabel>
            <h2 className="text-3xl sm:text-5xl font-black text-zinc-900 tracking-tighter uppercase mt-6 leading-none">
              Key <span className="text-emerald-600">Milestones.</span>
            </h2>
          </div>
          <div className="space-y-0 relative">
            <div className="absolute left-6 sm:left-8 top-0 bottom-0 w-px bg-zinc-100" />
            {milestones.map((m, i) => (
              <motion.div key={i}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="flex gap-6 sm:gap-10 py-8 relative"
              >
                <div className="w-12 h-12 sm:w-16 sm:h-16 bg-emerald-600 rounded-2xl flex items-center justify-center shrink-0 relative z-10 shadow-lg shadow-emerald-600/20">
                  <span className="text-white font-black text-xs sm:text-sm">{m.year}</span>
                </div>
                <div>
                  <h3 className="text-xl sm:text-2xl font-bold text-zinc-900 tracking-tight mb-2">{m.title}</h3>
                  <p className="text-zinc-500 font-light leading-relaxed">{m.desc}</p>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-16 px-4 sm:px-6">
        <div className="max-w-4xl mx-auto bg-zinc-900 rounded-[3rem] p-10 sm:p-16 text-center relative overflow-hidden">
          <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-600 rounded-full -mr-48 -mt-48 opacity-20 blur-[100px]" />
          <div className="relative z-10">
            <h2 className="text-3xl sm:text-5xl font-black text-white tracking-tighter uppercase mb-4">Join Our <span className="text-emerald-400">Mission.</span></h2>
            <p className="text-zinc-400 text-lg font-light mb-8 max-w-lg mx-auto">Be part of the agricultural intelligence revolution. Start your free trial today.</p>
            <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
              <button onClick={() => onNavigate('pricing')} className="bg-emerald-500 text-white px-10 py-4 rounded-2xl text-sm font-bold hover:bg-emerald-400 transition-all shadow-xl">
                Start Free Trial
              </button>
              <button onClick={() => onNavigate('contact')} className="text-white border border-zinc-700 px-10 py-4 rounded-2xl text-sm font-bold hover:bg-zinc-800 transition-all">
                Contact Us
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-12 px-4 border-t border-zinc-100">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-4">
          <p className="text-zinc-400 text-[11px] font-medium uppercase tracking-widest">© {new Date().getFullYear()} PlantIQ Systems Pvt. Ltd.</p>
          <div className="flex gap-6">
            <button onClick={() => onNavigate('landing')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Home</button>
            <button onClick={() => onNavigate('pricing')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Pricing</button>
            <button onClick={() => onNavigate('contact')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Contact</button>
          </div>
        </div>
      </footer>
    </div>
  );
}
