import React from 'react';
import { motion } from 'motion/react';
import {
  Sprout, Zap, Mail, Phone, MapPin, Clock, Send,
  MessageSquare, Globe, Headphones, Building2, ArrowRight
} from 'lucide-react';
import { useForm } from 'react-hook-form';
import { supabase } from '../lib/supabase';
import { sanitizeText } from '../lib/security';

interface ContactPageProps {
  onGetStarted: () => void;
  onNavigate: (page: string) => void;
}

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <span className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-50 text-emerald-700 rounded-full text-[10px] font-bold uppercase tracking-[0.24em] border border-emerald-100">
    <Zap className="w-3 h-3 fill-current" />
    {children}
  </span>
);

const contactMethods = [
  { icon: Mail, label: 'Email', value: 'hello@plantiq.io', desc: 'Drop us a line anytime', href: 'mailto:hello@plantiq.io' },
  { icon: Phone, label: 'Phone', value: '+91 1234-567-890', desc: 'Mon-Sat, 9AM-6PM IST', href: 'tel:+911234567890' },
  { icon: MapPin, label: 'Office', value: 'Kishtwar, J&K, India', desc: 'Visit by appointment', href: '#' },
  { icon: Headphones, label: 'Support', value: 'support@plantiq.io', desc: '4hr response for Pro users', href: 'mailto:support@plantiq.io' },
];

export default function ContactPage({ onGetStarted, onNavigate }: ContactPageProps) {
  const { register, handleSubmit, formState: { errors }, reset } = useForm();
  const [submitted, setSubmitted] = React.useState(false);
  const [submitting, setSubmitting] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);

  const onSubmit = async (data: any) => {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const fullName = sanitizeText(data.name || '', 120);
      const email = sanitizeText(data.email || '', 160);
      const nurseryName = sanitizeText(data.nursery || '', 160);
      const inquiryType = sanitizeText(data.type || 'demo', 40) || 'demo';
      const message = sanitizeText(data.message || '', 4000);

      if (!fullName || !email || !message) {
        throw new Error('Please fill in your name, email, and message.');
      }

      const { error } = await supabase
        .from('contact_submissions')
        .insert([{
          full_name: fullName,
          email,
          nursery_name: nurseryName || null,
          inquiry_type: inquiryType,
          message,
          status: 'new',
        }]);

      if (error) throw error;

      setSubmitted(true);
      reset();
    } catch (err: any) {
      setSubmitError(err?.message || 'Unable to submit message right now. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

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
            <button onClick={() => onNavigate('about')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">About</button>
            <button onClick={() => onNavigate('pricing')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Pricing</button>
            <span className="text-[11px] font-bold text-emerald-600 tracking-widest uppercase">Contact</span>
          </div>
          <button onClick={() => onNavigate('pricing')} className="bg-zinc-900 text-white px-6 py-2.5 rounded-xl text-sm font-bold hover:bg-emerald-600 transition-all">
            Start Free Trial
          </button>
        </div>
      </nav>

      {/* Hero */}
      <section className="pt-32 sm:pt-40 pb-16 px-4 sm:px-6 text-center relative overflow-hidden">
        <div className="absolute inset-0 -z-10">
          <div className="absolute top-0 right-1/4 w-[500px] h-[500px] bg-emerald-50 rounded-full blur-[120px] opacity-50" />
        </div>
        <SectionLabel>Get In Touch</SectionLabel>
        <h1 className="text-4xl sm:text-6xl md:text-7xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-4 leading-none">
          Let's <span className="text-emerald-600">Talk.</span>
        </h1>
        <p className="text-zinc-500 text-lg sm:text-xl font-light max-w-xl mx-auto">
          Have questions about PlantIQ? Want a live demo? Our team is ready to help you get started.
        </p>
      </section>

      {/* Contact Methods */}
      <section className="px-4 sm:px-6 pb-16">
        <div className="max-w-5xl mx-auto grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {contactMethods.map((method, i) => (
            <motion.a
              key={i}
              href={method.href}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}
              className="p-6 bg-white rounded-2xl border border-zinc-100 hover:shadow-xl hover:shadow-emerald-900/5 transition-all group text-center"
            >
              <div className="w-12 h-12 bg-emerald-50 rounded-xl flex items-center justify-center mx-auto mb-4 group-hover:bg-emerald-600 transition-colors">
                <method.icon className="w-6 h-6 text-emerald-600 group-hover:text-white transition-colors" />
              </div>
              <h3 className="font-bold text-zinc-900 mb-1 text-sm uppercase tracking-widest">{method.label}</h3>
              <p className="text-emerald-600 font-bold text-sm mb-1">{method.value}</p>
              <p className="text-zinc-400 text-xs">{method.desc}</p>
            </motion.a>
          ))}
        </div>
      </section>

      {/* Form + Map */}
      <section className="py-20 px-4 sm:px-6 bg-zinc-50">
        <div className="max-w-6xl mx-auto grid lg:grid-cols-2 gap-12 items-start">
          {/* Form */}
          <motion.div
            initial={{ opacity: 0, x: -30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            className="bg-white p-8 sm:p-12 rounded-[2.5rem] border border-zinc-100 shadow-sm"
          >
            <h2 className="text-2xl font-black text-zinc-900 tracking-tight mb-2">Send a Message</h2>
            <p className="text-zinc-500 text-sm font-light mb-8">Fill out the form and we'll get back to you within 24 hours.</p>

            {submitted ? (
              <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="text-center py-16">
                <div className="w-20 h-20 bg-emerald-100 rounded-full flex items-center justify-center mx-auto mb-6">
                  <Send className="w-10 h-10 text-emerald-600" />
                </div>
                <h3 className="text-2xl font-bold text-zinc-900 mb-2">Message Sent!</h3>
                <p className="text-zinc-500 font-light mb-6">We'll respond within 24 hours. Check your email for confirmation.</p>
                <button onClick={() => setSubmitted(false)} className="text-emerald-600 font-bold text-sm hover:underline">Send another message</button>
              </motion.div>
            ) : (
              <form onSubmit={handleSubmit(onSubmit)} className="space-y-5">
                {submitError && (
                  <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs font-semibold">
                    {submitError}
                  </div>
                )}
                <div className="grid sm:grid-cols-2 gap-5">
                  <div>
                    <label className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest block mb-2">Full Name *</label>
                    <input
                      {...register('name', { required: true })}
                      className="w-full px-4 py-3 bg-zinc-50 border border-zinc-100 rounded-xl text-sm font-medium text-zinc-900 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-all placeholder:text-zinc-300"
                      placeholder="Your name"
                    />
                    {errors.name && <p className="text-red-500 text-xs mt-1">Required</p>}
                  </div>
                  <div>
                    <label className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest block mb-2">Email *</label>
                    <input
                      {...register('email', { required: true, pattern: /^\S+@\S+$/ })}
                      type="email"
                      className="w-full px-4 py-3 bg-zinc-50 border border-zinc-100 rounded-xl text-sm font-medium text-zinc-900 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-all placeholder:text-zinc-300"
                      placeholder="you@company.com"
                    />
                    {errors.email && <p className="text-red-500 text-xs mt-1">Valid email required</p>}
                  </div>
                </div>

                <div>
                  <label className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest block mb-2">Nursery Name</label>
                  <input
                    {...register('nursery')}
                    className="w-full px-4 py-3 bg-zinc-50 border border-zinc-100 rounded-xl text-sm font-medium text-zinc-900 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-all placeholder:text-zinc-300"
                    placeholder="Your nursery or organization"
                  />
                </div>

                <div>
                  <label className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest block mb-2">Inquiry Type</label>
                  <select
                    {...register('type')}
                    className="w-full px-4 py-3 bg-zinc-50 border border-zinc-100 rounded-xl text-sm font-medium text-zinc-900 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-all"
                  >
                    <option value="demo">Request a Demo</option>
                    <option value="sales">Sales Inquiry</option>
                    <option value="support">Technical Support</option>
                    <option value="partnership">Partnership</option>
                    <option value="other">Other</option>
                  </select>
                </div>

                <div>
                  <label className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest block mb-2">Message *</label>
                  <textarea
                    {...register('message', { required: true })}
                    rows={5}
                    className="w-full px-4 py-3 bg-zinc-50 border border-zinc-100 rounded-xl text-sm font-medium text-zinc-900 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent transition-all resize-none placeholder:text-zinc-300"
                    placeholder="Tell us about your nursery and how we can help..."
                  />
                  {errors.message && <p className="text-red-500 text-xs mt-1">Required</p>}
                </div>

                <button
                  type="submit"
                  disabled={submitting}
                  className="w-full bg-zinc-900 text-white py-4 rounded-xl text-sm font-bold hover:bg-emerald-600 transition-all shadow-lg shadow-zinc-900/10 disabled:opacity-50 flex items-center justify-center gap-2"
                >
                  {submitting ? (
                    <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  ) : (
                    <>Send Message <ArrowRight className="w-4 h-4" /></>
                  )}
                </button>
              </form>
            )}
          </motion.div>

          {/* Info Side */}
          <motion.div
            initial={{ opacity: 0, x: 30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            className="space-y-8"
          >
            <div className="bg-zinc-900 rounded-[2.5rem] p-8 sm:p-12 text-white relative overflow-hidden">
              <div className="absolute top-0 right-0 w-64 h-64 bg-emerald-600 rounded-full -mr-32 -mt-32 opacity-20 blur-[80px]" />
              <div className="relative z-10">
                <MessageSquare className="w-10 h-10 text-emerald-400 mb-6" />
                <h3 className="text-2xl font-black tracking-tight mb-3">Schedule a Live Demo</h3>
                <p className="text-zinc-400 font-light mb-6">Book a 30-minute walkthrough of PlantIQ with our product specialists. See how it fits your exact workflow.</p>
                <button onClick={() => onNavigate('contact')} className="bg-emerald-500 text-white px-8 py-3 rounded-xl text-sm font-bold hover:bg-emerald-400 transition-all shadow-lg shadow-emerald-500/20 w-full">
                  Book Demo Call
                </button>
              </div>
            </div>

            <div className="bg-white rounded-[2.5rem] p-8 sm:p-12 border border-zinc-100">
              <Building2 className="w-10 h-10 text-emerald-600 mb-6" />
              <h3 className="text-xl font-black text-zinc-900 tracking-tight mb-3">Visit Our Office</h3>
              <p className="text-zinc-500 font-light mb-4">PlantIQ Systems Pvt. Ltd.</p>
              <div className="space-y-3 text-sm">
                <div className="flex items-center gap-3 text-zinc-500">
                  <MapPin className="w-4 h-4 text-emerald-600 shrink-0" />
                  <span>Tech Hub, Main Road, Kishtwar, Jammu & Kashmir, India - 182204</span>
                </div>
                <div className="flex items-center gap-3 text-zinc-500">
                  <Clock className="w-4 h-4 text-emerald-600 shrink-0" />
                  <span>Monday — Saturday, 9:00 AM — 6:00 PM IST</span>
                </div>
              </div>
            </div>

            <div className="p-6 bg-emerald-50 rounded-2xl border border-emerald-100 text-center">
              <p className="text-emerald-700 text-sm font-bold">🌱 Average response time: <span className="text-emerald-900">under 4 hours</span></p>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-12 px-4 border-t border-zinc-100">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-4">
          <p className="text-zinc-400 text-[11px] font-medium uppercase tracking-widest">© {new Date().getFullYear()} PlantIQ Systems Pvt. Ltd.</p>
          <div className="flex gap-6">
            <button onClick={() => onNavigate('landing')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Home</button>
            <button onClick={() => onNavigate('about')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">About</button>
            <button onClick={() => onNavigate('pricing')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Pricing</button>
          </div>
        </div>
      </footer>
    </div>
  );
}
