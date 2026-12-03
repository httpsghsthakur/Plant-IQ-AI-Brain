import React, { useState } from 'react';
import { motion } from 'motion/react';
import { ShieldCheck, CreditCard, Lock, ArrowRight, Sprout, CheckCircle2 } from 'lucide-react';
import { supabase } from '../lib/supabase';
import { sanitizeText } from '../lib/security';

interface CheckoutPageProps {
  planName: string;
  price: string;
  onNavigate: (page: string) => void;
  onSuccess: () => void;
}

export default function CheckoutPage({ planName, price, onNavigate, onSuccess }: CheckoutPageProps) {
  const [loading, setLoading] = useState(false);
  const [success, setSuccess] = useState(false);
  const [error, setError] = useState('');
  
  // Form state
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [cardNumber, setCardNumber] = useState('');
  const [expiry, setExpiry] = useState('');
  const [cvc, setCvc] = useState('');

  const handleCheckout = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError('');

    try {
      if (password.length < 12) {
        throw new Error("Use a password with at least 12 characters.");
      }

      // Simulate payment processing delay
      await new Promise(r => setTimeout(r, 2000));

      const sanitizedFullName = sanitizeText(name, 100);

      // Create the user account with role: nursery_owner
      const { error: authError } = await supabase.auth.signUp({
        email,
        password,
        options: {
          data: {
            full_name: sanitizedFullName,
            role: 'nursery_owner',
            plan: planName // Store which plan they bought
          }
        }
      });

      if (authError) throw authError;

      setSuccess(true);
      
      // Auto redirect to login after a few seconds
      setTimeout(() => {
        onSuccess();
      }, 3000);

    } catch (err: any) {
      setError(err.message || "Payment failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  if (success) {
    return (
      <div className="min-h-screen bg-stone-50 flex items-center justify-center p-4">
        <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="bg-white p-10 rounded-[2.5rem] shadow-xl max-w-md w-full text-center border border-stone-100">
          <div className="w-20 h-20 bg-emerald-100 rounded-full flex items-center justify-center mx-auto mb-6">
            <CheckCircle2 className="w-10 h-10 text-emerald-600" />
          </div>
          <h2 className="text-3xl font-black text-stone-900 mb-2">Payment Successful!</h2>
          <p className="text-stone-500 mb-8">Your account has been created. Redirecting you to login...</p>
          <div className="w-8 h-8 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin mx-auto" />
        </motion.div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-stone-50 flex items-center justify-center p-4 font-sans">
      <div className="max-w-5xl w-full grid md:grid-cols-2 gap-8 items-start">
        
        {/* Left Side - Checkout Form */}
        <motion.div initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} className="bg-white rounded-[2.5rem] p-8 sm:p-12 shadow-sm border border-stone-100">
          <button onClick={() => onNavigate('pricing')} className="text-sm font-bold text-stone-400 hover:text-stone-900 mb-8 flex items-center gap-2">
            ← Back to Pricing
          </button>
          
          <h2 className="text-3xl font-black text-stone-900 mb-2 tracking-tight">Complete Checkout</h2>
          <p className="text-stone-500 text-sm mb-8">Create your account and enter payment details.</p>

          {error && (
            <div className="mb-6 p-4 bg-red-50 text-red-600 text-sm rounded-2xl font-medium border border-red-100">
              {error}
            </div>
          )}

          <form onSubmit={handleCheckout} className="space-y-6">
            <div className="space-y-4">
              <h3 className="text-sm font-black uppercase tracking-widest text-stone-400">1. Account Details</h3>
              <div className="space-y-3">
                <input 
                  type="text" required placeholder="Full Name" value={name} onChange={e => setName(e.target.value)}
                  className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500" 
                />
                <input 
                  type="email" required placeholder="Email Address" value={email} onChange={e => setEmail(e.target.value)}
                  className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500" 
                />
                <input 
                  type="password" required placeholder="Password (min 12 characters)" value={password} onChange={e => setPassword(e.target.value)}
                  className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500" 
                />
              </div>
            </div>

            <div className="space-y-4 pt-4 border-t border-stone-100">
              <h3 className="text-sm font-black uppercase tracking-widest text-stone-400 flex items-center justify-between">
                2. Payment Details
                <CreditCard className="w-5 h-5" />
              </h3>
              <div className="space-y-3">
                <input 
                  type="text" required placeholder="Card Number (Demo: 4242 4242 4242 4242)" value={cardNumber} onChange={e => setCardNumber(e.target.value)}
                  className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500 font-mono" 
                />
                <div className="grid grid-cols-2 gap-3">
                  <input 
                    type="text" required placeholder="MM/YY" value={expiry} onChange={e => setExpiry(e.target.value)}
                    className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500 font-mono" 
                  />
                  <input 
                    type="text" required placeholder="CVC" value={cvc} onChange={e => setCvc(e.target.value)}
                    className="w-full px-4 py-3 bg-stone-50 border border-stone-100 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500 font-mono" 
                  />
                </div>
              </div>
            </div>

            <button disabled={loading} type="submit" className="w-full bg-emerald-600 text-white py-4 rounded-xl text-sm font-bold hover:bg-emerald-700 transition-all flex items-center justify-center gap-2 shadow-lg shadow-emerald-600/20 disabled:opacity-50">
              {loading ? <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" /> : <>Pay {price} & Create Account <ArrowRight className="w-4 h-4" /></>}
            </button>
            <p className="text-center text-xs text-stone-400 flex items-center justify-center gap-1">
              <Lock className="w-3 h-3" /> Secure 256-bit SSL encrypted payment
            </p>
          </form>
        </motion.div>

        {/* Right Side - Summary */}
        <motion.div initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} className="bg-stone-900 rounded-[2.5rem] p-8 sm:p-12 text-white relative overflow-hidden">
          <div className="absolute top-0 right-0 w-64 h-64 bg-emerald-600 rounded-full -mr-32 -mt-32 opacity-20 blur-[80px]" />
          
          <div className="relative z-10">
            <div className="mb-12">
              <div className="w-12 h-12 bg-emerald-500 rounded-xl flex items-center justify-center mb-6 shadow-xl shadow-emerald-500/20">
                <Sprout className="w-6 h-6 text-white" />
              </div>
              <h3 className="text-2xl font-black tracking-tight mb-2">Order Summary</h3>
              <p className="text-stone-400 text-sm">You are subscribing to PlantIQ.</p>
            </div>

            <div className="bg-white/5 border border-white/10 rounded-2xl p-6 mb-8">
              <div className="flex justify-between items-center mb-4 pb-4 border-b border-white/10">
                <div>
                  <p className="font-bold text-lg">{planName} Plan</p>
                  <p className="text-xs text-stone-400">10-Day Free Trial included</p>
                </div>
                <p className="text-2xl font-black">{price}</p>
              </div>
              <div className="flex justify-between items-center text-sm">
                <span className="text-stone-400">Total due today</span>
                <span className="font-bold">₹0.00</span>
              </div>
            </div>

            <div className="space-y-4 text-sm text-stone-400">
              <div className="flex items-start gap-3">
                <ShieldCheck className="w-5 h-5 text-emerald-400 shrink-0" />
                <p>Your 10-day trial starts immediately. You will be charged {price} after 10 days unless you cancel.</p>
              </div>
              <div className="flex items-start gap-3">
                <ShieldCheck className="w-5 h-5 text-emerald-400 shrink-0" />
                <p>Cancel anytime from your dashboard. No hidden fees or long-term contracts.</p>
              </div>
            </div>
          </div>
        </motion.div>

      </div>
    </div>
  );
}
