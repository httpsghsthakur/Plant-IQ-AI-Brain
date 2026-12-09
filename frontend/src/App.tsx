import React, { useState, useEffect, Suspense, lazy } from "react";
import { supabase } from "./lib/supabase";
import { UserProfile } from "./types";

// Prefetchable route loaders for zero-wait repeat navigation
const loadAdminLayout = () => import("./layouts/AdminLayout");
const loadCustomerLayout = () => import("./layouts/CustomerLayout");
const loadWorkerLayout = () => import("./layouts/WorkerLayout");
const loadLogin = () => import("./pages/Login");
const loadLanding = () => import("./pages/Landing");
const loadAboutPage = () => import("./pages/AboutPage");
const loadPricingPage = () => import("./pages/PricingPage");
const loadCheckoutPage = () => import("./pages/CheckoutPage");
const loadContactPage = () => import("./pages/ContactPage");

// Layouts
const AdminLayout = lazy(loadAdminLayout);
const CustomerLayout = lazy(loadCustomerLayout);
const WorkerLayout = lazy(loadWorkerLayout);

// Pages
const Login = lazy(loadLogin);
const Landing = lazy(loadLanding);
const AboutPage = lazy(loadAboutPage);
const PricingPage = lazy(loadPricingPage);
const CheckoutPage = lazy(loadCheckoutPage);
const ContactPage = lazy(loadContactPage);
const Traceability = lazy(() => import("./pages/Traceability"));
const PlantDetail = lazy(() => import("./pages/PlantDetail"));
const PendingApproval = lazy(() => import("./pages/worker/PendingApproval"));
const AdvisorChat = lazy(() => import("./components/ai/AdvisorChat"));
const BackendStatusIndicator = lazy(() => import("./components/BackendStatusIndicator"));

const LoadingScreen = () => (
  <div className="flex items-center justify-center h-screen bg-[#09090b] text-zinc-100">
    <div className="flex flex-col items-center gap-4">
      <div className="relative flex items-center justify-center">
        <div className="w-11 h-11 border-2 border-emerald-500/20 rounded-full" />
        <div className="w-11 h-11 border-2 border-emerald-500 border-t-transparent rounded-full animate-spin absolute" />
      </div>
      <div className="text-center">
        <p className="text-sm font-semibold tracking-tight text-white">PlantIQ</p>
        <p className="text-xs text-zinc-500 mt-0.5">Initializing workspace...</p>
      </div>
    </div>
  </div>
);

export default function App() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [showLogin, setShowLogin] = useState(false);
  const [publicView, setPublicView] = useState<'landing' | 'about' | 'pricing' | 'contact' | 'checkout'>('landing');
  const [checkoutData, setCheckoutData] = useState({ name: 'Professional', price: '₹4,999' });

  // Handle public traceability and plant routes
  const path = window.location.pathname;
  const isTraceRoute = path.startsWith("/trace/");
  const isPlantRoute = path.startsWith("/plant/");
  const qrCode = isTraceRoute ? path.split("/")[2] : null;
  const plantId = isPlantRoute ? path.split("/")[2] : null;

  useEffect(() => {
    // Prefetch high-intent public & auth route chunks once initial paint completes
    const prefetchPublicRoutes = () => {
      void loadPricingPage();
      void loadCheckoutPage();
      void loadLogin();
      void loadAboutPage();
      void loadContactPage();
    };
    const idleId =
      typeof window !== "undefined" && "requestIdleCallback" in window
        ? (window as any).requestIdleCallback(prefetchPublicRoutes, { timeout: 1500 })
        : setTimeout(prefetchPublicRoutes, 1200);

    return () => {
      if (typeof window !== "undefined" && "cancelIdleCallback" in window) {
        (window as any).cancelIdleCallback(idleId);
      } else {
        clearTimeout(idleId);
      }
    };
  }, []);

  useEffect(() => {
    // Check current session
    supabase.auth.getSession().then(({ data: { session } }) => {
      if (session) {
        fetchProfile(session.user.id, session.user.email || "");
      } else {
        setLoading(false);
      }
    });

    // Listen for auth changes
    const { data: { subscription: authSubscription } } = supabase.auth.onAuthStateChange((_event, session) => {
      if (session) {
        fetchProfile(session.user.id, session.user.email || "");
      } else {
        setUser(null);
        setLoading(false);
      }
    });

    return () => {
      authSubscription.unsubscribe();
    };
  }, []);

  // Real-time profile listener
  useEffect(() => {
    if (!user?.uid) return;

    const profileSubscription = supabase
      .channel(`public:profiles:id=eq.${user.uid}`)
      .on(
        'postgres_changes',
        {
          event: 'UPDATE',
          schema: 'public',
          table: 'profiles',
          filter: `id=eq.${user.uid}`,
        },
        (payload) => {
          const updatedData = payload.new;
          setUser(prev => prev ? {
            ...prev,
            fullName: updatedData.full_name,
            role: updatedData.role,
            nurseryId: updatedData.nursery_id,
            isVerified: updatedData.is_verified,
            avatarUrl: updatedData.avatar_url,
            phone: updatedData.phone,
            language: updatedData.language
          } : null);
        }
      )
      .subscribe();

    return () => {
      supabase.removeChannel(profileSubscription);
    };
  }, [user?.uid]);

  const fetchProfile = async (uid: string, email: string) => {
    try {
      const { data: { session } } = await supabase.auth.getSession();
      const metadata = session?.user?.user_metadata;

      const { data, error } = await supabase
        .from('profiles')
        .select('*')
        .eq('id', uid)
        .single();

      if (error && error.code !== 'PGRST116') {
        console.error('Error fetching profile:', error);
      }

      if (data) {
        let isVerified = data.is_verified;

        // If worker, check if they are in the workers table
        if (data.role === 'worker' && !isVerified) {
          try {
            const { data: workerData } = await supabase
              .from('workers')
              .select('id')
              .eq('user_id', uid)
              .maybeSingle();
              
            if (workerData) {
              isVerified = true;
              // Update profile since worker can update their own profile
              await supabase.from('profiles').update({ is_verified: true }).eq('id', uid);
            }
          } catch (e) {
            console.error('Error checking worker status:', e);
          }
        }

        setUser({
          uid: data.id,
          email: data.email,
          fullName: data.full_name,
          role: data.role,
          nurseryId: data.nursery_id,
          avatarUrl: data.avatar_url,
          phone: data.phone,
          emergencyContactName: data.emergency_contact_name,
          emergencyContactPhone: data.emergency_contact_phone,
          idProofType: data.id_proof_type,
          idProofNumber: data.id_proof_number,
          createdAt: data.created_at,
          isVerified: isVerified,
          isTwoFactorEnabled: data.is_two_factor_enabled,
          language: data.language
        });
      } else {
        // Create profile if it doesn't exist, using metadata from auth if available
        const newUser: UserProfile = {
          uid,
          email,
          fullName: metadata?.full_name || email.split('@')[0],
          phone: metadata?.phone || undefined,
          emergencyContactName: metadata?.emergency_contact_name || undefined,
          emergencyContactPhone: metadata?.emergency_contact_phone || undefined,
          idProofType: metadata?.id_proof_type || undefined,
          idProofNumber: metadata?.id_proof_number || undefined,
          role: metadata?.role || (email === "gt64384@gmail.com" ? "super_admin" : "nursery_owner"),
          nurseryId: metadata?.nursery_id || null,
          isVerified: metadata?.is_verified ?? (email === "gt64384@gmail.com" ? true : (metadata?.role === 'worker' ? false : true)),
          createdAt: new Date().toISOString(),
        };
        
        const { error: insertError } = await supabase
          .from('profiles')
          .insert([{
            id: uid,
            email: newUser.email,
            full_name: newUser.fullName,
            role: newUser.role,
            nursery_id: newUser.nurseryId,
            phone: newUser.phone,
            emergency_contact_name: newUser.emergencyContactName,
            emergency_contact_phone: newUser.emergencyContactPhone,
            id_proof_type: newUser.idProofType,
            id_proof_number: newUser.idProofNumber,
            is_verified: newUser.isVerified,
            created_at: newUser.createdAt
          }]);

        if (insertError) {
          console.error('Error creating profile:', insertError);
        }
        setUser(newUser);
      }
    } catch (err) {
      console.error('Unexpected error:', err);
    } finally {
      setLoading(false);
    }
  };

  const renderContent = () => {
    if (loading) {
      return <LoadingScreen />;
    }

    // Public Traceability Page
    if (isTraceRoute && qrCode) {
      return <Traceability qrCode={qrCode} user={user} />;
    }

    // Public Plant Detail Page
    if (isPlantRoute && plantId) {
      return <PlantDetail plantId={plantId} user={user} />;
    }

    if (!user) {
      if (showLogin) return <Login />;
      
      switch (publicView) {
        case 'about':
          return <AboutPage onGetStarted={() => setShowLogin(true)} onNavigate={(v: any) => setPublicView(v)} />;
        case 'pricing':
          return <PricingPage onGetStarted={() => setShowLogin(true)} 
                             onCheckout={(name, price) => { setCheckoutData({ name, price }); setPublicView('checkout'); }}
                             onNavigate={(v: any) => setPublicView(v)} />;
        case 'contact':
          return <ContactPage onGetStarted={() => setShowLogin(true)} onNavigate={(v: any) => setPublicView(v)} />;
        case 'checkout':
          return <CheckoutPage planName={checkoutData.name} price={checkoutData.price} onNavigate={(v: any) => setPublicView(v)} onSuccess={() => { setPublicView('landing'); setShowLogin(true); }} />;
        case 'landing':
        default:
          return <Landing onGetStarted={() => setShowLogin(true)} onNavigate={(v: any) => setPublicView(v)} onCheckout={(name, price) => { setCheckoutData({ name, price }); setPublicView('checkout'); }} />;
      }
    }

    // Render appropriate layout based on user role
    if (user.role === 'super_admin') {
      return <AdminLayout user={user} />;
    }

    if (user.role === 'worker') {
      if (!user.isVerified) {
        return <PendingApproval user={user} />;
      }
      return <WorkerLayout user={user} />;
    }

    return <CustomerLayout user={user} />;
  };

  return (
    <Suspense fallback={<LoadingScreen />}>
      {renderContent()}
      {user && (user.isVerified || user.role === 'nursery_owner' || user.role === 'manager') && <AdvisorChat />}
      <BackendStatusIndicator />
    </Suspense>
  );
}
