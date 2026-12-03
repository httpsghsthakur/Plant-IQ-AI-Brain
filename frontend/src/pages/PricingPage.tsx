import React from 'react';
import { motion } from 'motion/react';
import {
  Sprout, ArrowRight, CheckCircle2, Zap, X, Star,
  Rocket, Crown, Building2, Clock, Shield, Headphones,
  Users, BarChart3, Wifi, Bot, Package, Globe
} from 'lucide-react';

interface PricingPageProps {
  onGetStarted: () => void;
  onCheckout: (planName: string, price: string) => void;
  onNavigate: (page: string) => void;
}

const SectionLabel = ({ children }: { children: React.ReactNode }) => (
  <span className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-50 text-emerald-700 rounded-full text-[10px] font-bold uppercase tracking-[0.24em] border border-emerald-100">
    <Zap className="w-3 h-3 fill-current" />
    {children}
  </span>
);

const plans = [
  {
    name: 'Growth',
    icon: Rocket,
    price: '₹1,499',
    period: '/month',
    badge: null,
    desc: 'For small nurseries starting their digital transformation journey.',
    color: 'emerald',
    features: [
      { text: 'Up to 2,000 plants', included: true },
      { text: '3 nursery zones', included: true },
      { text: 'QR-based traceability', included: true },
      { text: 'Basic analytics dashboard', included: true },
      { text: '5 team members', included: true },
      { text: 'Email support (48hr response)', included: true },
      { text: 'Monthly reports', included: true },
      { text: 'IoT sensor integration', included: false },
      { text: 'AI disease detection', included: false },
      { text: 'Predictive analytics', included: false },
    ],
  },
  {
    name: 'Professional',
    icon: Crown,
    price: '₹4,999',
    period: '/month',
    badge: 'Most Popular',
    desc: 'For growing nurseries that need AI insights and full IoT integration.',
    color: 'emerald',
    popular: true,
    features: [
      { text: 'Unlimited plants', included: true },
      { text: 'Unlimited zones', included: true },
      { text: 'Advanced QR + RFID traceability', included: true },
      { text: 'Full analytics suite', included: true },
      { text: '25 team members', included: true },
      { text: 'Priority support (4hr response)', included: true },
      { text: 'Real-time IoT sensor monitoring', included: true },
      { text: 'AI disease detection', included: true },
      { text: 'Predictive yield analytics', included: true },
      { text: 'Custom report builder', included: true },
      { text: 'Worker payroll automation', included: true },
      { text: 'Inventory management', included: true },
    ],
  },
  {
    name: 'Enterprise',
    icon: Building2,
    price: 'Custom',
    period: '',
    badge: null,
    desc: 'Tailored for multi-site operations requiring dedicated infrastructure and SLA guarantees.',
    color: 'zinc',
    features: [
      { text: 'Everything in Professional', included: true },
      { text: 'Multi-nursery management', included: true },
      { text: 'Dedicated account manager', included: true },
      { text: 'Custom AI model training', included: true },
      { text: 'On-premise deployment option', included: true },
      { text: '99.9% uptime SLA guarantee', included: true },
      { text: 'Unlimited team members', included: true },
      { text: 'White-label branding', included: true },
      { text: 'SSO & advanced security', included: true },
      { text: '24/7 phone support', included: true },
    ],
  },
];

const faqs = [
  {
    q: 'How does the 10-day free trial work?',
    a: 'You get full access to the Professional plan for 10 days. No credit card required. At the end of the trial, choose a plan or your data is safely preserved for 30 days.',
  },
  {
    q: 'Can I switch plans at any time?',
    a: 'Absolutely. Upgrade or downgrade anytime. When upgrading, you only pay the prorated difference. When downgrading, the credit is applied to future billing.',
  },
  {
    q: 'Is there a long-term contract?',
    a: 'No contracts. All plans are month-to-month. Annual billing is available at a 20% discount. Cancel anytime with zero penalties.',
  },
  {
    q: 'What payment methods are accepted?',
    a: 'We accept all major credit/debit cards, UPI, net banking, and wire transfers for Enterprise plans. All payments are processed securely via Razorpay.',
  },
  {
    q: 'Do you offer discounts for NGOs or research institutions?',
    a: 'Yes! We offer up to 50% discount for verified non-profit organizations, academic institutions, and government agricultural programs. Contact us for details.',
  },
  {
    q: 'What happens to my data if I cancel?',
    a: 'Your data remains accessible in read-only mode for 30 days after cancellation. You can export all your data at any time. After 30 days, data is permanently deleted per our privacy policy.',
  },
];

export default function PricingPage({ onGetStarted, onCheckout, onNavigate }: PricingPageProps) {
  const [openFaq, setOpenFaq] = React.useState<number | null>(null);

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
            <span className="text-[11px] font-bold text-emerald-600 tracking-widest uppercase">Pricing</span>
            <button onClick={() => onNavigate('contact')} className="text-[11px] font-bold text-zinc-400 hover:text-emerald-600 transition-colors tracking-widest uppercase">Contact</button>
          </div>
          <button onClick={onGetStarted} className="bg-zinc-900 text-white px-6 py-2.5 rounded-xl text-sm font-bold hover:bg-emerald-600 transition-all">
            Start Free Trial
          </button>
        </div>
      </nav>

      {/* Hero */}
      <section className="pt-32 sm:pt-40 pb-16 px-4 sm:px-6 text-center">
        <SectionLabel>Simple, Transparent Pricing</SectionLabel>
        <h1 className="text-4xl sm:text-6xl md:text-7xl font-black text-zinc-900 tracking-tighter uppercase mt-6 mb-4 leading-none">
          Invest in <span className="text-emerald-600">Growth.</span>
        </h1>
        <p className="text-zinc-500 text-lg sm:text-xl font-light max-w-2xl mx-auto mb-6">
          Every plan includes a <strong className="text-zinc-900 font-bold">10-day free trial</strong> with full Professional features. No credit card required.
        </p>
        <div className="inline-flex items-center gap-2 px-4 py-2 bg-amber-50 text-amber-700 rounded-full text-xs font-bold border border-amber-100">
          <Clock className="w-3.5 h-3.5" />
          Save 20% with annual billing
        </div>
      </section>

      {/* Plans */}
      <section className="px-4 sm:px-6 pb-24">
        <div className="max-w-6xl mx-auto grid md:grid-cols-3 gap-6 items-start">
          {plans.map((plan, idx) => (
            <motion.div
              key={plan.name}
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.15 }}
              className={`rounded-[2.5rem] border relative overflow-hidden flex flex-col ${
                plan.popular
                  ? 'bg-zinc-900 border-zinc-800 text-white shadow-2xl shadow-zinc-900/30 md:scale-105 md:-my-4 p-8 sm:p-10'
                  : 'bg-white border-zinc-100 text-zinc-900 p-8'
              }`}
            >
              {plan.badge && (
                <div className="absolute top-6 right-6">
                  <span className="px-3 py-1 bg-emerald-500 text-white text-[9px] font-bold uppercase tracking-widest rounded-full flex items-center gap-1">
                    <Star className="w-3 h-3 fill-current" /> {plan.badge}
                  </span>
                </div>
              )}

              <div className={`w-12 h-12 rounded-2xl flex items-center justify-center mb-6 ${
                plan.popular ? 'bg-emerald-500/20' : 'bg-emerald-50'
              }`}>
                <plan.icon className={`w-6 h-6 ${plan.popular ? 'text-emerald-400' : 'text-emerald-600'}`} />
              </div>

              <h3 className={`text-lg font-bold uppercase tracking-widest mb-2 ${plan.popular ? 'text-emerald-400' : 'text-emerald-600'}`}>
                {plan.name}
              </h3>

              <div className="flex items-end gap-1 mb-3">
                <span className="text-5xl font-black tracking-tight">{plan.price}</span>
                {plan.period && <span className={`text-sm font-medium mb-2 ${plan.popular ? 'text-zinc-400' : 'text-zinc-400'}`}>{plan.period}</span>}
              </div>

              <p className={`text-sm mb-8 font-light leading-relaxed ${plan.popular ? 'text-zinc-400' : 'text-zinc-500'}`}>
                {plan.desc}
              </p>

              <ul className="space-y-3 mb-10 flex-1">
                {plan.features.map((f, i) => (
                  <li key={i} className={`flex items-start gap-3 text-sm ${!f.included ? 'opacity-40' : ''}`}>
                    {f.included ? (
                      <CheckCircle2 className={`w-4 h-4 mt-0.5 shrink-0 ${plan.popular ? 'text-emerald-400' : 'text-emerald-600'}`} />
                    ) : (
                      <X className="w-4 h-4 mt-0.5 shrink-0 text-zinc-300" />
                    )}
                    <span className={`font-medium ${plan.popular ? 'text-zinc-300' : 'text-zinc-600'}`}>{f.text}</span>
                  </li>
                ))}
              </ul>

              <button onClick={() => plan.price === 'Custom' ? onNavigate('contact') : onCheckout(plan.name, plan.price)} className={`w-full py-4 rounded-2xl text-sm font-bold transition-all ${
                plan.popular
                  ? 'bg-emerald-500 text-white hover:bg-emerald-400 shadow-xl shadow-emerald-500/20'
                  : plan.price === 'Custom'
                    ? 'bg-zinc-900 text-white hover:bg-zinc-800'
                    : 'bg-zinc-100 text-zinc-900 hover:bg-zinc-200'
              }`}>
                {plan.price === 'Custom' ? 'Contact Sales' : 'Start 10-Day Free Trial'}
              </button>
            </motion.div>
          ))}
        </div>

        {/* Trial Banner */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="max-w-4xl mx-auto mt-16 p-8 sm:p-10 bg-emerald-50 rounded-[2rem] border border-emerald-100 flex flex-col sm:flex-row items-center gap-6 sm:gap-10"
        >
          <div className="w-16 h-16 bg-emerald-600 rounded-2xl flex items-center justify-center shrink-0 shadow-xl shadow-emerald-600/20">
            <Shield className="w-8 h-8 text-white" />
          </div>
          <div className="flex-1 text-center sm:text-left">
            <h3 className="text-xl font-bold text-zinc-900 mb-1">10-Day Free Trial on Every Plan</h3>
            <p className="text-zinc-500 text-sm font-light">Full access to Professional features. No credit card. No commitment. Your data is preserved for 30 days even after trial ends.</p>
          </div>
          <button onClick={() => onCheckout('Professional', '₹4,999')} className="bg-emerald-600 text-white px-8 py-3 rounded-xl text-sm font-bold hover:bg-emerald-500 transition-all shrink-0 shadow-lg shadow-emerald-600/20">
            Try Free Now
          </button>
        </motion.div>
      </section>

      {/* Feature Comparison */}
      <section className="py-24 px-4 sm:px-6 bg-zinc-50">
        <div className="max-w-5xl mx-auto">
          <h2 className="text-3xl sm:text-4xl font-black text-zinc-900 tracking-tighter text-center mb-16 uppercase">
            Full Feature <span className="text-zinc-300">Comparison.</span>
          </h2>

          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b-2 border-zinc-200">
                  <th className="text-left py-4 px-4 font-bold text-zinc-400 uppercase tracking-widest text-xs">Feature</th>
                  <th className="py-4 px-4 font-bold text-zinc-900 text-center">Growth</th>
                  <th className="py-4 px-4 font-bold text-emerald-600 text-center">Professional</th>
                  <th className="py-4 px-4 font-bold text-zinc-900 text-center">Enterprise</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['Plant Tracking', '2,000', 'Unlimited', 'Unlimited'],
                  ['Zones', '3', 'Unlimited', 'Unlimited'],
                  ['Team Members', '5', '25', 'Unlimited'],
                  ['QR Traceability', '✓', '✓', '✓'],
                  ['RFID Support', '—', '✓', '✓'],
                  ['IoT Sensors', '—', '✓', '✓'],
                  ['AI Disease Detection', '—', '✓', '✓'],
                  ['Predictive Analytics', '—', '✓', '✓'],
                  ['Worker Payroll', '—', '✓', '✓'],
                  ['Custom Reports', '—', '✓', '✓'],
                  ['Multi-Nursery', '—', '—', '✓'],
                  ['Custom AI Training', '—', '—', '✓'],
                  ['White-Label', '—', '—', '✓'],
                  ['On-Premise Option', '—', '—', '✓'],
                  ['SLA Guarantee', '—', '—', '99.9%'],
                  ['Support', 'Email', 'Priority', '24/7 Phone'],
                ].map(([feature, g, p, e], i) => (
                  <tr key={i} className="border-b border-zinc-100 hover:bg-white transition-colors">
                    <td className="py-3 px-4 font-medium text-zinc-700">{feature}</td>
                    <td className="py-3 px-4 text-center text-zinc-500">{g}</td>
                    <td className="py-3 px-4 text-center font-medium text-emerald-600">{p}</td>
                    <td className="py-3 px-4 text-center text-zinc-500">{e}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* FAQ */}
      <section className="py-24 px-4 sm:px-6">
        <div className="max-w-3xl mx-auto">
          <h2 className="text-3xl sm:text-4xl font-black text-zinc-900 tracking-tighter text-center mb-16 uppercase">
            Common <span className="text-emerald-600">Questions.</span>
          </h2>

          <div className="space-y-3">
            {faqs.map((faq, i) => (
              <div key={i} className="border border-zinc-100 rounded-2xl overflow-hidden">
                <button
                  onClick={() => setOpenFaq(openFaq === i ? null : i)}
                  className="w-full flex items-center justify-between p-6 text-left hover:bg-zinc-50 transition-colors"
                >
                  <span className="font-bold text-zinc-900 pr-4">{faq.q}</span>
                  <ArrowRight className={`w-5 h-5 text-zinc-400 shrink-0 transition-transform ${openFaq === i ? 'rotate-90' : ''}`} />
                </button>
                {openFaq === i && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    className="px-6 pb-6"
                  >
                    <p className="text-zinc-500 font-light leading-relaxed">{faq.a}</p>
                  </motion.div>
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-16 px-4 sm:px-6">
        <div className="max-w-4xl mx-auto bg-zinc-900 rounded-[3rem] p-10 sm:p-16 text-center relative overflow-hidden">
          <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-600 rounded-full -mr-48 -mt-48 opacity-20 blur-[100px]" />
          <div className="relative z-10">
            <h2 className="text-3xl sm:text-5xl font-black text-white tracking-tighter uppercase mb-4 leading-none">
              Start Growing <span className="text-emerald-400">Smarter.</span>
            </h2>
            <p className="text-zinc-400 text-lg font-light mb-8 max-w-lg mx-auto">10-day free trial. No credit card needed. Full access to every feature.</p>
            <button onClick={() => onCheckout('Professional', '₹4,999')} className="bg-emerald-500 text-white px-12 py-5 rounded-2xl text-lg font-bold hover:bg-emerald-400 transition-all shadow-2xl shadow-emerald-500/20">
              Launch Your Free Trial
            </button>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-12 px-4 border-t border-zinc-100">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-4">
          <p className="text-zinc-400 text-[11px] font-medium uppercase tracking-widest">© {new Date().getFullYear()} PlantIQ Systems Pvt. Ltd.</p>
          <div className="flex gap-6">
            <button onClick={() => onNavigate('landing')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Home</button>
            <button onClick={() => onNavigate('about')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">About</button>
            <button onClick={() => onNavigate('contact')} className="text-[11px] font-bold text-zinc-400 hover:text-zinc-900 uppercase tracking-widest">Contact</button>
          </div>
        </div>
      </footer>
    </div>
  );
}
