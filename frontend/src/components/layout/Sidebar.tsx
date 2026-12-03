import React from 'react';
import { LayoutDashboard, Sprout, Users, Thermometer, ShieldAlert, Settings, LogOut, ShoppingCart, BarChart3, Users2, Activity } from 'lucide-react';
import { useAuth } from '../auth/AuthGuard';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
}

const Sidebar: React.FC<SidebarProps> = ({ activeTab, setActiveTab }) => {
  const { user, logout } = useAuth();

  const menuItems = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, roles: ['super_admin', 'nursery_owner', 'manager'] },
    { id: 'plants', label: 'Plants', icon: Sprout, roles: ['super_admin', 'nursery_owner', 'manager', 'worker'] },
    { id: 'workers', label: 'Workers', icon: Users, roles: ['super_admin', 'nursery_owner', 'manager'] },
    { id: 'iot', label: 'IoT Sensors', icon: Thermometer, roles: ['super_admin', 'nursery_owner', 'manager'] },
    { id: 'diseases', label: 'AI Disease', icon: ShieldAlert, roles: ['super_admin', 'nursery_owner', 'manager', 'worker'] },
    { id: 'orders', label: 'Orders', icon: ShoppingCart, roles: ['super_admin', 'nursery_owner', 'manager', 'buyer'] },
    { id: 'analytics', label: 'Analytics', icon: BarChart3, roles: ['super_admin', 'nursery_owner'] },
    { id: 'admin', label: 'Platform Admin', icon: Activity, roles: ['super_admin'] },
  ];

  const filteredItems = menuItems.filter(item => item.roles.includes(user?.role || 'buyer'));

  return (
    <div className="w-64 h-screen bg-emerald-900 text-white flex flex-col fixed left-0 top-0 z-20">
      <div className="p-6 flex items-center gap-3 border-b border-emerald-800">
        <div className="w-10 h-10 bg-emerald-500 rounded-xl flex items-center justify-center">
          <Sprout className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="font-bold text-lg leading-tight">PlantIQ</h1>
          <p className="text-xs text-emerald-400">Smart Nursery</p>
        </div>
      </div>

      <nav className="flex-1 p-4 space-y-2 overflow-y-auto">
        {filteredItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id)}
            className={cn(
              "w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-200 group",
              activeTab === item.id 
                ? "bg-emerald-500 text-white shadow-lg shadow-emerald-900/50" 
                : "text-emerald-300 hover:bg-emerald-800/50 hover:text-white"
            )}
          >
            <item.icon className={cn(
              "w-5 h-5",
              activeTab === item.id ? "text-white" : "text-emerald-400 group-hover:text-white"
            )} />
            <span className="font-medium">{item.label}</span>
          </button>
        ))}
      </nav>

      <div className="p-4 border-t border-emerald-800 space-y-4">
        <div className="flex items-center gap-3 px-4 py-2">
          <div className="w-10 h-10 bg-emerald-700 rounded-full flex items-center justify-center text-emerald-200 font-bold">
            {user?.fullName?.charAt(0)}
          </div>
          <div className="overflow-hidden">
            <p className="text-sm font-medium truncate">{user?.fullName}</p>
            <p className="text-xs text-emerald-400 capitalize">{user?.role?.replace('_', ' ')}</p>
          </div>
        </div>
        <button
          onClick={logout}
          className="w-full flex items-center gap-3 px-4 py-3 rounded-xl text-emerald-300 hover:bg-red-900/30 hover:text-red-400 transition-all duration-200"
        >
          <LogOut className="w-5 h-5" />
          <span className="font-medium">Logout</span>
        </button>
      </div>
    </div>
  );
};

export default Sidebar;
