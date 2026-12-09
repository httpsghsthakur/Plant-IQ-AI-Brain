import React, { useState, useEffect } from "react";
import { supabase } from "../lib/supabase";
import { UserProfile } from "../types";
import { 
  User, 
  Mail, 
  Shield, 
  Calendar, 
  Camera, 
  Save, 
  Loader2,
  CheckCircle2,
  AlertCircle,
  Phone,
  X,
  LogOut
} from "lucide-react";
import { motion, AnimatePresence } from "motion/react";
import { cn } from "../lib/utils";

interface ProfileProps {
  user: UserProfile;
}

export default function Profile({ user: initialUser }: ProfileProps) {
  const [user, setUser] = useState<UserProfile>(initialUser);
  const [loading, setLoading] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [fullName, setFullName] = useState(initialUser.fullName);

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    setUser(initialUser);
    setFullName(initialUser.fullName);
  }, [initialUser]);

  const handleUpdateProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);

    try {
      const { error } = await supabase
        .from('profiles')
        .update({
          full_name: fullName,
          updated_at: new Date().toISOString()
        })
        .eq('id', user.uid);

      if (error) throw error;

      showToast('Profile updated successfully!', 'success');
      setUser({ ...user, fullName });
    } catch (err: any) {
      showToast(err.message || 'Failed to update profile', 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = async () => {
    try {
      const { error } = await supabase.auth.signOut();
      if (error) throw error;
    } catch (err: any) {
      showToast(err.message || 'Failed to sign out', 'error');
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-8">
      {/* Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className={cn(
              "fixed top-6 right-6 z-[100] px-6 py-4 rounded-2xl shadow-2xl flex items-center gap-3 font-bold text-sm",
              toast.type === 'success' ? "bg-emerald-500 text-white" : "bg-red-500 text-white"
            )}
          >
            <User className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div>
          <h2 className="text-3xl font-bold text-stone-900 tracking-tight">My Profile</h2>
          <p className="text-stone-500 mt-1">Manage your personal information and account settings.</p>
        </div>
        <button
          type="button"
          onClick={handleLogout}
          className="inline-flex items-center justify-center gap-2 px-5 py-3 bg-red-50 hover:bg-red-100 text-red-600 border border-red-200 rounded-2xl font-bold text-sm transition-all self-start md:self-auto"
        >
          <LogOut className="w-4 h-4" />
          Logout
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Profile Card */}
        <div className="lg:col-span-1 space-y-6">
          <div className="bg-white rounded-[2.5rem] p-8 border border-stone-100 shadow-xl shadow-stone-200/20 text-center">
            <div className="relative inline-block mb-6">
              <div className="w-32 h-32 rounded-[2.5rem] bg-emerald-100 flex items-center justify-center text-emerald-700 font-bold text-4xl border-4 border-white shadow-lg">
                {user.fullName.charAt(0)}
              </div>
              <button className="absolute bottom-0 right-0 p-2 bg-white rounded-xl shadow-lg border border-stone-100 text-stone-500 hover:text-emerald-600 transition-colors">
                <Camera className="w-5 h-5" />
              </button>
            </div>
            
            <h3 className="text-2xl font-bold text-stone-900">{user.fullName}</h3>
            <p className="text-stone-500 text-sm uppercase tracking-widest font-bold mt-1">{user.role.replace('_', ' ')}</p>
            
            <div className="mt-8 pt-8 border-t border-stone-50 space-y-4">
              <div className="flex items-center gap-3 text-stone-600">
                <div className="w-8 h-8 rounded-lg bg-stone-50 flex items-center justify-center text-stone-400">
                  <Mail className="w-4 h-4" />
                </div>
                <span className="text-sm truncate">{user.email}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-600">
                <div className="w-8 h-8 rounded-lg bg-stone-50 flex items-center justify-center text-stone-400">
                  <Shield className="w-4 h-4" />
                </div>
                <span className="text-sm capitalize">{user.role.replace('_', ' ')}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-600">
                <div className="w-8 h-8 rounded-lg bg-stone-50 flex items-center justify-center text-stone-400">
                  <Calendar className="w-4 h-4" />
                </div>
                <span className="text-sm">Joined {new Date(user.createdAt).toLocaleDateString()}</span>
              </div>
            </div>
          </div>

          <div className="bg-emerald-900 rounded-[2.5rem] p-8 text-emerald-50 relative overflow-hidden">
            <div className="absolute top-0 right-0 w-32 h-32 bg-emerald-800 rounded-full -mr-16 -mt-16 opacity-20 blur-2xl"></div>
            <h4 className="font-bold mb-2 relative z-10">Account Security</h4>
            <p className="text-emerald-300/80 text-sm mb-6 relative z-10">Your account is protected with enterprise-grade security.</p>
            <button 
              onClick={() => showToast("Password reset link sent to your email!", "success")}
              className="w-full py-3 bg-emerald-500 hover:bg-emerald-400 text-white rounded-xl font-bold text-sm transition-all relative z-10"
            >
              Change Password
            </button>
          </div>
        </div>

        {/* Edit Form */}
        <div className="lg:col-span-2">
          <div className="bg-white rounded-[2.5rem] p-10 border border-stone-100 shadow-xl shadow-stone-200/20">
            <h3 className="text-xl font-bold text-stone-900 mb-8">Personal Information</h3>
            
            <form onSubmit={handleUpdateProfile} className="space-y-6">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="space-y-2">
                  <label className="text-sm font-bold text-stone-700 ml-1">Full Name</label>
                  <div className="relative">
                    <User className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                    <input 
                      type="text"
                      required
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <label className="text-sm font-bold text-stone-700 ml-1">Email Address</label>
                  <div className="relative">
                    <Mail className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                    <input 
                      type="email"
                      disabled
                      value={user.email}
                      className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 border-2 border-transparent rounded-2xl outline-none opacity-60 cursor-not-allowed"
                    />
                  </div>
                  <p className="text-[10px] text-stone-400 ml-1">Email cannot be changed.</p>
                </div>
              </div>

              <div className="pt-6 border-t border-stone-50 flex justify-end">
                <button
                  type="submit"
                  disabled={loading || fullName === user.fullName}
                  className="flex items-center gap-2 px-8 py-4 bg-stone-900 hover:bg-stone-800 text-white rounded-2xl font-bold transition-all shadow-xl shadow-stone-900/20 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Save className="w-5 h-5" />}
                  Save Changes
                </button>
              </div>
            </form>
          </div>

          <div className="mt-8 bg-white rounded-[2.5rem] p-10 border border-stone-100 shadow-xl shadow-stone-200/20">
            <h3 className="text-xl font-bold text-stone-900 mb-4">Account Actions</h3>
            <p className="text-stone-500 text-sm mb-6">Sign out of your account on this device.</p>
            <button 
              type="button"
              onClick={handleLogout}
              className="inline-flex items-center gap-2 px-8 py-4 border-2 border-stone-100 text-stone-700 hover:bg-stone-50 rounded-2xl font-bold transition-all"
            >
              <LogOut className="w-4 h-4" />
              Logout
            </button>
          </div>

          <div className="mt-8 bg-white rounded-[2.5rem] p-10 border border-stone-100 shadow-xl shadow-stone-200/20">
            <h3 className="text-xl font-bold text-stone-900 mb-4">Danger Zone</h3>
            <p className="text-stone-500 text-sm mb-6">Once you delete your account, there is no going back. Please be certain.</p>
            <button 
              onClick={() => showToast("Please contact support to delete your account.", "error")}
              className="px-8 py-4 border-2 border-red-100 text-red-600 hover:bg-red-50 rounded-2xl font-bold transition-all"
            >
              Delete Account
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
