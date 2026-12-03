import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  CheckCircle2, 
  Clock, 
  AlertCircle, 
  Calendar, 
  User, 
  MoreVertical,
  Trash2,
  Edit2,
  X,
  Save,
  Tag,
  Flag
} from "lucide-react";
import { Task, Worker, UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { format } from "date-fns";
import { supabase } from "../lib/supabase";

export default function Tasks({ user }: { user: UserProfile }) {
  const [tasks, setTasks] = useState<Task[]>([]);
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [newTask, setNewTask] = useState<Partial<Task>>({
    status: 'pending',
    priority: 'medium'
  });

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    const fetchData = async () => {
      try {
        // Fetch workers for assignment
        const { data: workersData } = await supabase
          .from('workers')
          .select('*')
          .eq('nursery_id', user.nurseryId);
        if (workersData) {
          setWorkers(workersData.map(w => ({
            id: w.id,
            fullName: w.full_name,
            role: w.role,
            status: w.status,
            nurseryId: w.nursery_id,
            baseSalary: w.base_salary,
            joinDate: w.join_date,
            email: w.email,
            phone: w.phone
          })) as Worker[]);
        }

        // Fetch tasks
        const { data: tasksData } = await supabase
          .from('tasks')
          .select('*')
          .eq('nursery_id', user.nurseryId)
          .order('created_at', { ascending: false });
        if (tasksData) {
          setTasks(tasksData.map(t => ({
            id: t.id,
            title: t.title,
            description: t.description,
            assignedTo: t.assigned_to,
            dueDate: t.due_date,
            status: t.status,
            priority: t.priority,
            nurseryId: t.nursery_id,
            createdAt: t.created_at
          })) as Task[]);
        }

      } catch (error) {
        console.error('Error fetching tasks data:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();

    // Real-time subscriptions
    const workersSub = supabase
      .channel('workers-changes-tasks')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'workers', filter: `nursery_id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    const tasksSub = supabase
      .channel('tasks-changes-tasks')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'tasks', filter: `nursery_id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(workersSub);
      supabase.removeChannel(tasksSub);
    };
  }, [user.nurseryId]);

  const handleAddTask = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('tasks')
        .insert([{
          title: newTask.title,
          description: newTask.description,
          assigned_to: newTask.assignedTo,
          due_date: newTask.dueDate,
          status: newTask.status,
          priority: newTask.priority,
          nursery_id: user.nurseryId,
          created_at: new Date().toISOString()
        }]);
      if (error) throw error;

      showToast("Task created successfully!", "success");
      setShowAddModal(false);
      setNewTask({ status: 'pending', priority: 'medium' });
    } catch (error: any) {
      console.error('Error adding task:', error);
      showToast(error.message || "Failed to create task.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleUpdateStatus = async (taskId: string, status: Task['status']) => {
    try {
      const { error } = await supabase
        .from('tasks')
        .update({ status })
        .eq('id', taskId);
      if (error) throw error;
      showToast(`Task marked as ${status.replace('_', ' ')}!`, "success");
    } catch (error: any) {
      console.error('Error updating task status:', error);
      showToast(error.message || "Failed to update task status.", "error");
    }
  };

  const handleDeleteTask = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this task?")) return;
    try {
      const { error } = await supabase
        .from('tasks')
        .delete()
        .eq('id', id);
      if (error) throw error;
      showToast("Task deleted successfully!", "success");
    } catch (error: any) {
      console.error('Error deleting task:', error);
      showToast(error.message || "Failed to delete task.", "error");
    }
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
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
            <CheckCircle2 className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Tasks</h2>
          <p className="text-stone-500 mt-1">Assign and monitor daily nursery operations.</p>
        </div>
        <button 
          onClick={() => setShowAddModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Create Task
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {tasks.map((task) => (
          <motion.div
            key={task.id}
            layout
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8 hover:shadow-xl transition-all group relative"
          >
            <div className="flex items-start justify-between mb-6">
              <div className={cn(
                "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider",
                task.priority === 'high' ? "bg-red-50 text-red-600" :
                task.priority === 'medium' ? "bg-amber-50 text-amber-600" :
                "bg-emerald-50 text-emerald-600"
              )}>
                {task.priority} Priority
              </div>
              <div className="flex items-center gap-2">
                <button 
                  onClick={() => handleUpdateStatus(task.id, task.status === 'completed' ? 'pending' : 'completed')}
                  className={cn(
                    "p-2 rounded-xl transition-all",
                    task.status === 'completed' ? "bg-emerald-50 text-emerald-600" : "bg-stone-50 text-stone-300 hover:text-emerald-600"
                  )}
                >
                  <CheckCircle2 className="w-5 h-5" />
                </button>
                <button 
                  onClick={() => handleDeleteTask(task.id)}
                  className="p-2 text-stone-300 hover:text-red-500 transition-colors opacity-0 group-hover:opacity-100"
                >
                  <Trash2 className="w-5 h-5" />
                </button>
              </div>
            </div>

            <h3 className={cn(
              "text-xl font-bold text-stone-900 mb-2",
              task.status === 'completed' && "line-through text-stone-400"
            )}>
              {task.title}
            </h3>
            <p className="text-stone-500 text-sm mb-6 line-clamp-2">{task.description}</p>

            <div className="space-y-4 pt-6 border-t border-stone-50">
              <div className="flex items-center justify-between text-sm">
                <div className="flex items-center gap-2 text-stone-500">
                  <User className="w-4 h-4" />
                  <span className="font-medium">
                    {workers.find(w => w.id === task.assignedTo)?.fullName || "Unassigned"}
                  </span>
                </div>
                <div className="flex items-center gap-2 text-stone-500">
                  <Calendar className="w-4 h-4" />
                  <span className="font-medium">{task.dueDate ? format(new Date(task.dueDate), 'MMM d') : "No due date"}</span>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <div className={cn(
                  "px-3 py-1 rounded-lg text-[10px] font-bold uppercase tracking-wider",
                  task.status === 'completed' ? "bg-emerald-50 text-emerald-600" :
                  task.status === 'in_progress' ? "bg-blue-50 text-blue-600" :
                  "bg-stone-100 text-stone-500"
                )}>
                  {task.status.replace('_', ' ')}
                </div>
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      <AnimatePresence>
        {showAddModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-[2.5rem] w-full max-w-lg shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                <h3 className="text-xl font-bold text-stone-900">Create New Task</h3>
                <button onClick={() => setShowAddModal(false)} className="p-2 hover:bg-stone-200 rounded-xl transition-colors">
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleAddTask} className="space-y-6">
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Task Title</label>
                      <input 
                        type="text" 
                        required
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewTask({...newTask, title: e.target.value})}
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Description</label>
                      <textarea 
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        rows={3}
                        onChange={(e) => setNewTask({...newTask, description: e.target.value})}
                      />
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Assign To</label>
                        <select 
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewTask({...newTask, assignedTo: e.target.value})}
                        >
                          <option value="">Select Worker</option>
                          {workers.map(w => (
                            <option key={w.id} value={w.id}>{w.fullName}</option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Due Date</label>
                        <input 
                          type="date" 
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewTask({...newTask, dueDate: e.target.value})}
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Priority</label>
                      <div className="flex gap-4">
                        {['low', 'medium', 'high'].map((p) => (
                          <button
                            key={p}
                            type="button"
                            onClick={() => setNewTask({...newTask, priority: p as any})}
                            className={cn(
                              "flex-1 py-3 rounded-xl text-xs font-bold uppercase tracking-wider transition-all",
                              newTask.priority === p 
                                ? "bg-stone-900 text-white" 
                                : "bg-stone-100 text-stone-400 hover:bg-stone-200"
                            )}
                          >
                            {p}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-white pb-2 border-t border-stone-100 mt-6">
                    <button
                      type="button"
                      onClick={() => setShowAddModal(false)}
                      className="w-full sm:flex-1 px-6 py-3 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-6 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg flex items-center justify-center gap-2 disabled:opacity-50"
                    >
                      {saving ? "Creating..." : "Create Task"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
