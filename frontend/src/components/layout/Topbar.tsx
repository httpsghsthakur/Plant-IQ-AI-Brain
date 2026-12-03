import React from 'react';
import { Bell, Search, MapPin, Calendar, Menu } from 'lucide-react';
import { useAuth } from '../auth/AuthGuard';
import { format } from 'date-fns';

const Topbar: React.FC = () => {
  const { user } = useAuth();

  return (
    <header className="h-20 bg-white border-b border-slate-200 flex items-center justify-between px-8 sticky top-0 z-10 shadow-sm">
      <div className="flex items-center gap-8 flex-1">
        <div className="relative max-w-md w-full">
          <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-slate-400" />
          <input
            type="text"
            placeholder="Search plants, workers, or orders..."
            className="w-full pl-12 pr-4 py-2.5 bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all text-sm"
          />
        </div>
        <div className="hidden md:flex items-center gap-2 text-slate-500 text-sm">
          <MapPin className="w-4 h-4 text-emerald-600" />
          <span className="font-medium">Jammu & Kashmir, India</span>
        </div>
      </div>

      <div className="flex items-center gap-6">
        <div className="hidden lg:flex flex-col items-end gap-0.5">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <Calendar className="w-4 h-4 text-emerald-600" />
            {format(new Date(), 'EEEE, MMMM do')}
          </div>
          <p className="text-xs text-slate-500">PlantIQ Management Portal</p>
        </div>

        <div className="h-8 w-px bg-slate-200" />

        <div className="flex items-center gap-4">
          <button className="relative p-2.5 bg-slate-50 text-slate-600 rounded-xl hover:bg-slate-100 transition-colors group">
            <Bell className="w-5 h-5 group-hover:text-emerald-600" />
            <span className="absolute top-2 right-2 w-2.5 h-2.5 bg-red-500 border-2 border-white rounded-full" />
          </button>
          
          <div className="flex items-center gap-3 pl-2">
            <div className="w-10 h-10 bg-emerald-100 text-emerald-700 rounded-xl flex items-center justify-center font-bold shadow-inner">
              {user?.fullName?.charAt(0)}
            </div>
            <div className="hidden sm:block">
              <p className="text-sm font-bold text-slate-900 leading-none">{user?.fullName}</p>
              <p className="text-[10px] text-emerald-600 font-bold uppercase tracking-wider mt-1">{user?.role?.replace('_', ' ')}</p>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};

export default Topbar;
