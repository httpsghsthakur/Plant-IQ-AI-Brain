export type UserRole = 'super_admin' | 'nursery_owner' | 'manager' | 'worker' | 'buyer' | 'support';

export interface UserProfile {
  uid: string;
  email: string;
  fullName: string;
  role: UserRole;
  nurseryId?: string;
  avatarUrl?: string;
  phone?: string;
  emergencyContactName?: string;
  emergencyContactPhone?: string;
  idProofType?: string;
  idProofNumber?: string;
  createdAt: string;
  isVerified?: boolean;
  isTwoFactorEnabled?: boolean;
  language?: string;
}

export interface Nursery {
  id: string;
  name: string;
  ownerId: string;
  description?: string;
  type: string;
  address: string;
  city: string;
  state: string;
  pincode: string;
  phone?: string;
  email?: string;
  registrationNumber?: string;
  latitude?: number;
  longitude?: number;
  capacity: number;
  isVerified: boolean;
  createdAt: string;
  logoUrl?: string;
  coverPhotoUrl?: string;
  licenseDocumentUrl?: string;
  subscriptionId?: string;
  gstNumber?: string;
}

export interface PlantVariety {
  id: string;
  name: string;
  scientificName?: string;
  category: string;
  description?: string;
  imageUrl?: string;
  averageGrowthDays?: number;
  idealTempMin?: number;
  idealTempMax?: number;
  origin?: string;
  wateringInstructions?: string;
  sunlightRequirements?: string;
  soilType?: string;
  buyLink?: string;
  createdAt: string;
}

export interface Plant {
  id: string;
  nurseryId: string;
  zoneId?: string;
  varietyId: string;
  qrCode: string;
  plantCode: string;
  status: 'active' | 'available' | 'sold' | 'dead' | 'transferred' | 'reserved';
  stage: 'seedling' | 'vegetative' | 'grafted' | 'flowering' | 'fruiting';
  plantedDate: string;
  health: 'healthy' | 'diseased' | 'stressed';
  price?: number;
  photoUrl?: string;
  nfcUid?: string;
  varietyName?: string;
  zoneName?: string;
  source?: string;
  parentPlantId?: string;
  currentHeightCm?: number;
  expectedHarvestDate?: string;
  actualHarvestDate?: string;
  grade?: string;
  notes?: string;
  lastWateredAt?: string;
  lastFertilizedAt?: string;
  soilMoisture?: number;
  humidity?: number;
  liveTemperature?: number;
  alerts?: string[];
  ageDays?: number;
  treeSize?: 'small' | 'medium' | 'large';
  growthRate?: 'slow' | 'moderate' | 'fast';
}

export interface PlantEvent {
  id: string;
  plantId: string;
  eventType: 'planted' | 'watered' | 'fertilized' | 'grafted' | 'diseased' | 'treated' | 'harvested' | 'transferred';
  description: string;
  performedBy: string;
  eventDate: string;
  metadata?: any;
  photoUrl?: string;
}

export interface IoTReading {
  id: string;
  sensorId: string;
  nurseryId: string;
  zoneId?: string;
  type: 'soil_moisture' | 'temperature' | 'humidity' | 'light' | 'ph' | 'soil_temp';
  value: number;
  unit: string;
  timestamp: string;
}

export interface IoTSensor {
  id: string;
  nurseryId: string;
  zoneId?: string;
  deviceId: string;
  sensorType: string;
  locationDescription?: string;
  isActive: boolean;
  batteryLevel?: number;
  lastReadingAt?: string;
  alertThresholdMin?: number;
  alertThresholdMax?: number;
}

export interface SensorAlert {
  id: string;
  sensor_id: string;
  alert_type: 'threshold_exceeded' | 'offline' | 'low_battery';
  message: string;
  value?: number;
  threshold?: number;
  acknowledged: boolean;
  acknowledged_by?: string;
  acknowledged_at?: string;
  created_at: string;
  sensorName?: string;
}

export interface Zone {
  id: string;
  nurseryId: string;
  name: string;
  type: 'greenhouse' | 'polyhouse' | 'open_field' | 'shade_net';
  capacity: number;
  currentCount: number;
  description?: string;
  climateZone?: 'hot_dry' | 'hot_humid' | 'cold_dry' | 'cold_humid';
  soilType?: 'sandy' | 'clay' | 'loamy';
  createdAt: string;
}

export interface Worker {
  id: string;
  userId?: string;
  nurseryId: string;
  fullName: string;
  email?: string;
  phone: string;
  role: 'manager' | 'worker' | 'supervisor' | 'grafting_specialist';
  status: 'active' | 'inactive';
  baseSalary: number;
  joinedDate: string;
  avatarUrl?: string;
  nfcCardUid?: string;
  emergencyContactName?: string;
  emergencyContactPhone?: string;
  idProofType?: string;
  idProofNumber?: string;
  bankAccountNumber?: string;
  bankIfsc?: string;
}

export interface Attendance {
  id: string;
  workerId: string;
  nurseryId: string;
  date: string;
  checkIn: string;
  checkOut?: string;
  status: 'present' | 'absent' | 'leave' | 'half_day';
  notes?: string;
  workHours?: number;
}

export interface Payroll {
  id: string;
  workerId: string;
  nurseryId: string;
  month: string; // YYYY-MM
  baseSalary: number;
  bonus: number;
  deductions: number;
  netSalary: number;
  status: 'pending' | 'paid';
  paidDate?: string;
  createdAt: string;
}

export interface Task {
  id: string;
  nurseryId: string;
  assignedTo?: string;
  assignedBy: string;
  title: string;
  description?: string;
  zoneId?: string;
  priority: 'low' | 'medium' | 'high' | 'urgent';
  status: 'pending' | 'in_progress' | 'completed' | 'cancelled';
  dueDate?: string;
  completedAt?: string;
  verificationPhotoUrl?: string;
}

export interface Order {
  id: string;
  orderNumber: string;
  nurseryId: string;
  customerId: string;
  buyerName: string;
  items: {
    plantId: string;
    varietyName: string;
    price: number;
    quantity: number;
  }[];
  totalAmount: number;
  status: 'pending' | 'confirmed' | 'shipped' | 'delivered' | 'cancelled';
  paymentStatus: 'pending' | 'paid' | 'failed' | 'refunded';
  paymentMethod?: string;
  razorpayOrderId?: string;
  razorpayPaymentId?: string;
  shippingAddress?: string;
  trackingNumber?: string;
  createdAt: string;
}

export interface Supplier {
  id: string;
  nurseryId: string;
  name: string;
  contactPerson?: string;
  phone?: string;
  email?: string;
  address?: string;
  supplierType: 'plants' | 'seeds' | 'fertilizers' | 'equipment' | 'other';
  rating?: number;
  isActive: boolean;
}

export interface Customer {
  id: string;
  nurseryId: string;
  userId?: string;
  fullName: string;
  phone?: string;
  email?: string;
  address?: string;
  city?: string;
  totalPurchases: number;
  totalOrders: number;
  loyaltyPoints: number;
}

export interface SubscriptionPlan {
  id: string;
  name: string;
  description?: string;
  priceMonthly: number;
  priceYearly: number;
  maxPlants: number;
  maxUsers: number;
  maxStorageGb: number;
  features: any;
  isActive: boolean;
}

export interface Subscription {
  id: string;
  nurseryId: string;
  planId: string;
  status: 'trialing' | 'active' | 'past_due' | 'cancelled' | 'expired';
  billingCycle: 'monthly' | 'yearly';
  currentPeriodStart: string;
  currentPeriodEnd: string;
  trialEnd?: string;
}

export interface Invoice {
  id: string;
  invoiceId: string;
  nurseryId: string;
  customerId?: string;
  customerName?: string;
  userId?: string;
  orderId?: string;
  subtotal: number;
  gstAmount: number;
  totalAmount: number;
  status: 'draft' | 'generated' | 'sent' | 'paid' | 'overdue' | 'cancelled';
  paymentMethod?: string;
  dueDate?: string;
  createdAt: string;
  billingAddress?: string;
  shippingAddress?: string;
  items?: InvoiceItem[];
  qrCode?: string;
  pdfUrl?: string;
}

export interface InvoiceItem {
  id: string;
  invoiceId: string;
  productId: string;
  productName: string;
  quantity: number;
  unitPrice: number;
  totalPrice: number;
  taxRate: number;
  hsnCode?: string;
}

export interface Payment {
  id: string;
  invoiceId: string;
  paymentStatus: 'pending' | 'success' | 'failed' | 'refunded';
  transactionId?: string;
  paymentSource?: string;
  paidAt?: string;
}

export interface SupportTicket {
  id: string;
  ticketNumber: string;
  nurseryId: string;
  userId: string;
  subject: string;
  description: string;
  status: 'open' | 'in_progress' | 'resolved' | 'closed';
  priority: 'low' | 'medium' | 'high' | 'urgent';
  assignedTo?: string;
  createdAt: string;
  resolvedAt?: string;
}

export interface Notification {
  id: string;
  userId: string;
  title: string;
  message: string;
  type: 'order' | 'task' | 'alert' | 'system';
  link?: string;
  isRead: boolean;
  createdAt: string;
}

export interface ActivityLog {
  id: string;
  userId: string;
  action: string;
  resourceType: string;
  resourceId?: string;
  details?: any;
  ipAddress?: string;
  createdAt: string;
}

export interface AIAnalysis {
  id: string;
  plantId: string;
  nurseryId: string;
  healthStatus: 'Healthy' | 'Warning' | 'Critical';
  detectedIssues?: string;
  recommendations?: string;
  environmentalData?: {
    temp?: number;
    humidity?: number;
    soilMoisture?: number;
    [key: string]: any;
  };
  rawResponse?: string;
  performedBy?: string;
  createdAt: string;
}

export type PlantActionType =
  | 'watering'
  | 'fertilizing'
  | 'pruning'
  | 'inspection'
  | 'disease_treatment'
  | 'grafting'
  | 'custom';

export interface NurseryMachine {
  id: string;
  nurseryId: string;
  machineId: string;
  bluetoothId: string;
  name?: string;
  status: 'online' | 'offline' | 'maintenance' | 'paired';
  lastSeenAt?: string;
}

export interface PlantRfidLink {
  plantId: string;
  nurseryId: string;
  rfidTag: string;
  linkedAt: string;
  linkedByWorkerId?: string;
}

export interface GraftMetadata {
  parentPlantId: string;
  donorPlantId: string;
  graftType?: string;
  graftMethod?: string;
  unionStatus?: 'pending' | 'successful' | 'failed';
  notes?: string;
}

export interface PlantAction {
  id: string;
  plantId: string;
  nurseryId: string;
  workerId: string;
  workerName?: string;
  machineId: string;
  machineName?: string;
  actionType: PlantActionType;
  timestamp: string;
  metadata?: Record<string, any>;
  graft?: GraftMetadata;
  plantCode?: string;
  plantVarietyName?: string;
}

export interface RfidScanEvent {
  rfidTag: string;
  machineId: string;
  timestamp: string;
}

export interface BluetoothMachineConnection {
  deviceId: string;
  deviceName: string;
  bluetoothId: string;
  machine?: NurseryMachine | null;
  isConnected: boolean;
  lastScan?: RfidScanEvent | null;
}

export interface ActionFilters {
  workerId?: string;
  machineId?: string;
  plantId?: string;
  actionType?: PlantActionType;
  from?: string;
  to?: string;
}
