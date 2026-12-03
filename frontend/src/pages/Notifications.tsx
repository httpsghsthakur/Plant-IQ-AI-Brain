import React, { useState, useEffect } from "react";
import { 
  Bell, 
  X, 
  CheckCircle2, 
  AlertCircle, 
  Info, 
  Clock, 
  Trash2,
  MoreVertical,
  Check,
  Search,
  Filter
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { Notification, UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { formatDistanceToNow } from "date-fns";

export default function Notifications({ user }: { user: UserProfile }) {
  const [notifications, setNotifications] = useState<Notification[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!user.uid) return;

    const fetchNotifications = async () => {
      const { data, error } = await supabase
        .from('notifications')
        .select('*')
        .eq('user_id', user.uid)
        .order('created_at', { ascending: false })
        .limit(50);
      
      if (error) {
        console.error("Error fetching notifications:", error);
      } else {
        setNotifications(data.map(n => ({
          id: n.id,
          userId: n.user_id,
          title: n.title,
          message: n.message,
          type: n.type,
          isRead: n.is_read,
          createdAt: n.created_at
        })) as Notification[]);
      }
      setLoading(false);
    };

    fetchNotifications();

    const channel = supabase
      .channel('notifications_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'notifications', filter: `user_id=eq.${user.uid}` }, () => {
        fetchNotifications();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user.uid]);

  const handleMarkAsRead = async (id: string) => {
    try {
      const { error } = await supabase
        .from('notifications')
        .update({ is_read: true })
        .eq('id', id);
      
      if (error) throw error;
    } catch (error) {
      console.error(error);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      const { error } = await supabase
        .from('notifications')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
    } catch (error) {
      console.error(error);
    }
  };

  const handleMarkAllAsRead = async () => {
    try {
      const { error } = await supabase
        .from('notifications')
        .update({ is_read: true })
        .eq('user_id', user.uid)
        .eq('is_read', false);
      
      if (error) throw error;
    } catch (error) {
      console.error(error);
    }
  };

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Notifications</h2>
          <p className="text-stone-500 mt-1">Stay updated with your nursery activities and alerts.</p>
        </div>
        <div className="flex items-center gap-4">
          <button 
            onClick={handleMarkAllAsRead}
            className="text-xs font-bold text-emerald-600 uppercase tracking-widest hover:text-emerald-700 transition-all flex items-center gap-2"
          >
            <Check className="w-4 h-4" />
            Mark all as read
          </button>
          <button className="p-2 hover:bg-stone-50 rounded-xl transition-all">
            <Filter className="w-5 h-5 text-stone-400" />
          </button>
        </div>
      </div>

      <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="divide-y divide-stone-50">
          {notifications.length > 0 ? notifications.map((notification) => (
            <motion.div
              key={notification.id}
              layout
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              className={cn(
                "p-6 flex items-start gap-4 hover:bg-stone-50/50 transition-all group",
                !notification.isRead && "bg-emerald-50/30"
              )}
            >
              <div className={cn(
                "w-12 h-12 rounded-2xl flex items-center justify-center shrink-0",
                notification.type === 'alert' ? "bg-amber-50 text-amber-600" :
                notification.type === 'system' ? "bg-blue-50 text-blue-600" :
                notification.type === 'order' ? "bg-emerald-50 text-emerald-600" :
                "bg-stone-50 text-stone-600"
              )}>
                {notification.type === 'alert' ? <AlertCircle className="w-6 h-6" /> :
                 notification.type === 'system' ? <Info className="w-6 h-6" /> :
                 notification.type === 'order' ? <CheckCircle2 className="w-6 h-6" /> :
                 <Bell className="w-6 h-6" />}
              </div>

              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between mb-1">
                  <h4 className={cn(
                    "font-bold text-stone-900 truncate",
                    !notification.isRead ? "text-stone-900" : "text-stone-600"
                  )}>
                    {notification.title}
                  </h4>
                  <span className="text-[10px] font-bold text-stone-400 uppercase tracking-wider whitespace-nowrap ml-4">
                    {formatDistanceToNow(new Date(notification.createdAt), { addSuffix: true })}
                  </span>
                </div>
                <p className="text-sm text-stone-500 line-clamp-2 mb-3">{notification.message}</p>
                
                <div className="flex items-center gap-4">
                  {!notification.isRead && (
                    <button 
                      onClick={() => handleMarkAsRead(notification.id)}
                      className="text-xs font-bold text-emerald-600 uppercase tracking-widest hover:text-emerald-700 transition-all"
                    >
                      Mark as read
                    </button>
                  )}
                  <button 
                    onClick={() => handleDelete(notification.id)}
                    className="text-xs font-bold text-red-500 uppercase tracking-widest hover:text-red-600 transition-all opacity-0 group-hover:opacity-100"
                  >
                    Delete
                  </button>
                </div>
              </div>
            </motion.div>
          )) : (
            <div className="p-20 text-center">
              <div className="w-20 h-20 rounded-full bg-stone-50 flex items-center justify-center text-stone-300 mx-auto mb-6">
                <Bell className="w-10 h-10" />
              </div>
              <h3 className="text-xl font-bold text-stone-900 mb-2">No notifications yet</h3>
              <p className="text-stone-400 max-w-xs mx-auto">
                We'll notify you when something important happens in your nursery.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
