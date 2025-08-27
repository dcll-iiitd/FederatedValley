
##################################
### Main: Server side optimization and testing
#################################
# Initiate the NN

from sys import float_info
from util_data import *
from util_models import *
from util_general import *
import os 
import yaml

def parse_arguments():
    # Create argument parser
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.config = "//home/somya/new_project/config.yaml"
    if args.config:
        with open(args.config, "r") as file:
            yaml_config = yaml.safe_load(file)
        return yaml_config



def log_results_to_csv(file_path, round_number, mse):
       file_exists = os.path.isfile(file_path)
       with open(file_path, 'a', newline='') as csvfile:
        fieldnames = ['Round', 'MSE']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        # If the file does not exist, write the header
        if not file_exists:
            writer.writeheader()
        writer.writerow({'Round': round_number, 'MSE': mse}) 
args_required = parse_arguments()
  
seed = args_required['seed']
dataset = args_required['dataset']
algorithm = args_required['algorithm']
model = args_required['model']
num_clients = args_required['num_clients']
num_participating_clients = args_required['num_participating_clients']
num_rounds = args_required['num_rounds']
alpha = args_required['alpha']


print_every_test = 5
print_every_train = 5


filename = "results_"+str(seed)+"_"+algorithm+"_"+dataset+"_"+model+"_"+str(num_clients)+"_"+str(num_participating_clients)+"_"+str(num_rounds)+"_"+str(alpha)
filename_txt = filename + ".txt"


if(dataset=='CIFAR100'):
  n_c = 100
elif (dataset == 'EMNIST' or dataset == 'femnist'):
  n_c = 62
elif (dataset == 'shakespeare'):
  n_c = 68
else: n_c = 10






adabound_params = {
    'lr': 0.01,  # Learning rate
    'betas': (0.9, 0.999),
    'final_lr': 0.1,
    'gamma': 1e-3,
    'eps': 1e-8,
    'weight_decay': 0
}
feddowg_first_step = True
feddowg_r2 = 0.0          # This will store r_t^2
feddowg_vt = 0.0           # This will store the sum v_t
w_init_dowg = None         # Will store the initial global model
dowg_eps = 0.2


np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True

beta1 = 0.9
beta2 = 0.99
new_beta1 =1
new_beta2 =1
mt =0
vt =0
u_t_ada = 0
v_t_ada =0
rho_infinity = 2/(1-beta2) - 1 
final_lr = 0.1
gamma = 0.001
dataset_train, dataset_test_global = get_dataset(dataset, num_clients, n_c, alpha, True)



dict_results = {} ###dictionary to store results for all algorithms


###Default training parameters for all algorithms

args={
"bs":50,   ###batch size
"cp":20,   ### number of local steps
"device":'cuda:2',
"rounds":num_rounds, 
"num_clients": num_clients,
"num_participating_clients":num_participating_clients
}




net_glob_org = get_model(model,n_c).to(args['device'])




algs = [algorithm]
d0 = 1e-6
d_max = d0
d_coef = 1.0 

decay=  0.998
max_norm = 10
use_gradient_clipping = True
weight_decay = 0.0001

adabound_step = 0



if(dataset=='CIFAR10'):
  eta_l_fedadabound = 0.1
  eta_l_fedavg = 0.01
  eta_l_fedadadelta = 0.1
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fednadam = 0.01
  eta_l_fedradam = 0.001
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01
  eta_l_fedamsbound = 0.1
  eta_l_fedprodigy = 0.01

  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadadelta = 0.1
  eta_g_fedadabound = 0.1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 0.1
  eta_g_fedavgm = 1
  eta_g_fednadam = 0.1
  eta_g_fedradam = 0.1
  eta_g_fedrmsprop = 0.1
  eta_g_fedprodigy = 1
  
  

  epsilon_fedexp = 0.001
  epsilon_rmsprop = 0.01
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001
  
elif(dataset=='CINIC10'):
  eta_l_fedavg = 0.01
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01

  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 1
  eta_g_fedavgm = 1
  
 


  epsilon_fedexp =  0.001
  epsilon_rmsprop = 0.01
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001

elif(dataset=='CIFAR100'):
  eta_l_fedadabound = 0.1
  eta_l_fedavg = 0.01
  eta_l_fedadadelta = 0.1
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fednadam = 0.01
  eta_l_fedradam = 0.001
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01
  eta_l_fedamsbound = 0.1
  eta_l_fedprodigy = 0.01


  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadadelta = 0.1
  eta_g_fedadabound = 0.1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 0.1
  eta_g_fedavgm = 1
  eta_g_fednadam = 0.1
  eta_g_fedradam = 0.1
  eta_g_fedrmsprop = 0.1
  eta_g_fedprodigy = 1
  

  epsilon_fedexp = 0.001
  epsilon_rmsprop = 0.1
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001
elif(dataset=='MNIST'):
  eta_l_fedprodigy=0.1
  eta_l_fedadabound = 0.1
  eta_l_fedavg = 0.01
  eta_l_fedadadelta = 0.1
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fednadam = 0.01
  eta_l_fedradam = 0.001
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01
  eta_l_fedamsbound = 0.1

  eta_g_fedprodigy = 1
  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadadelta = 0.1
  eta_g_fedadabound = 0.1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 0.1
  eta_g_fedavgm = 1
  eta_g_fednadam = 0.1
  eta_g_fedradam = 0.1
  eta_g_fedrmsprop = 0.1
  

  epsilon_fedexp = 0.001
  epsilon_rmsprop = 0.1
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001
# elif(dataset=='EMNIST'):
#   eta_l_fedavg = 0.1
#   eta_l_fedexp = 0.1
#   eta_l_scaffold = 0.1
#   eta_l_scaffold_exp = 0.1
#   eta_l_fedadagrad = 0.1
#   eta_l_fedprox = 0.1
#   eta_l_fedprox_exp = 0.1
#   eta_l_fedadam = 0.1
#   eta_l_fedavgm = 0.316
#   eta_l_fedavgm_exp = 0.316

#   eta_g_fedavg = 1
#   eta_g_scaffold = 1
#   eta_g_fedadagrad = 0.316
#   eta_g_fedadam = 0.316
#   eta_g_fedprox = 1
#   eta_g_fedavgm = 1
 

#   epsilon_fedexp = 0.1
#   epsilon_scaffold_exp = 0.1
#   epsilon_fedprox_exp = 0.1
#   epsilon_fedavgm_exp = 0.1

elif(dataset=='femnist'):
  eta_l_fedadabound = 0.1
  eta_l_fedavg = 0.01
  eta_l_fedadadelta = 0.1
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fedprodigy = 0.01
  eta_l_fednadam = 0.01
  eta_l_fedradam = 0.001
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01
  eta_l_fedamsbound = 0.1


  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadadelta = 0.1
  eta_g_fedadabound = 0.1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 0.1
  eta_g_fedavgm = 1
  eta_g_fednadam = 0.1
  eta_g_fedradam = 0.1
  eta_g_fedrmsprop = 0.1
  eta_g_fedprodigy = 1
  

  epsilon_fedexp = 0.001
  epsilon_rmsprop = 0.1
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001
elif(dataset=='shakespeare'):
  eta_l_dowg = 0.01
  eta_l_fedadabound = 0.1
  eta_l_fedprodigy = 0.1
  eta_l_fedavg = 0.01
  eta_l_fedadadelta = 0.1
  eta_l_fedexp = 0.01
  eta_l_scaffold = 0.01
  eta_l_scaffold_exp = 0.01
  eta_l_fedadagrad = 0.01
  eta_l_fedprox = 0.01
  eta_l_fedprox_exp = 0.01
  eta_l_fedadam = 0.01
  eta_l_fednadam = 0.01
  eta_l_fedradam = 0.001
  eta_l_fedavgm = 0.01
  eta_l_fedavgm_exp = 0.01
  eta_l_fedamsbound = 0.1


  eta_g_fedavg = 1
  eta_g_scaffold = 1
  eta_g_fedprox = 1
  eta_g_fedadadelta = 0.1
  eta_g_fedadabound = 0.1
  eta_g_fedadagrad = 0.1
  eta_g_fedadam = 0.1
  eta_g_fedavgm = 1
  eta_g_fednadam = 0.1
  eta_g_fedradam = 0.1
  eta_g_fedrmsprop = 0.1
  eta_g_fedprodigy = 0.1
  

  epsilon_fedexp = 0.001
  epsilon_rmsprop = 0.1
  epsilon_scaffold_exp = 0.001
  epsilon_fedprox_exp = 0.001
  epsilon_fedavgm_exp = 0.001

epsilon_fedadagrad = 0.01
epsilon_fedadam = 0.1
  
if(dataset=='EMNIST'):
    epsilon_fedadagrad = 0.0316
    epsilon_fedadam = 0.0316
    

v_t_rms =0
mu_fedprox = 0

if(dataset=='CIFAR10'):
  mu_fedprox = 0.01
  
if(dataset=='CINIC10'):
  mu_fedprox = 1
  
if(dataset=='EMNIST'):
  mu_fedprox = 0.001
 
if (dataset=='CIFAR100'):
  mu_fedprox = 0.01
if(dataset=='shakespeare' or 'femnist'):
  mu_fedprox = 0.1

 





eta_l_algs = {'fedavgm(exp)': eta_l_fedavgm_exp, 'fedavgm': eta_l_fedavgm,'feddowg':0.01,'fedadam':eta_l_fedadam, 'fedprodigy':eta_l_fedprodigy,'fedprox':eta_l_fedprox, 'fedprox(exp)': eta_l_fedprox_exp, 'fedavg': eta_l_fedavg, 'fedadagrad': eta_l_fedadagrad, 'fedexp': eta_l_fedexp, 'scaffold': eta_l_scaffold, 'scaffold(exp)': eta_l_scaffold_exp,'fednadam': eta_l_fednadam, 'fedradam': eta_l_fedradam, 'fedrmsprop' : 0.01,'fedadadelta' : eta_l_fedadadelta,'fedadabound' : eta_l_fedadabound , 'feddog':0.1,'fedamsgrad' : eta_l_fedadam,'fedamsbound': eta_l_fedadam,'fedadamax':0.002}

eta_g_algs = {'fedavgm(exp)': 'adaptive', 'fedavgm': eta_g_fedavgm,'fedadam':eta_g_fedadam, 'feddowg':1,'fedprox':eta_g_fedprox,'fedprodigy':eta_g_fedprodigy, 'fedprox(exp)': 'adaptive', 'fedavg':1, 'fedadagrad': eta_g_fedadagrad, 'fedexp': 'adaptive', 'scaffold': eta_g_scaffold, 'scaffold(exp)': 'adaptive','fednadam':eta_g_fednadam,'fedradam': eta_g_fedradam,'fedrmsprop' : eta_g_fedrmsprop,'fedadadelta':1,'fedadabound' : 'adaptive','fedamsgrad': 1,'fedamsbound': 'adaptive','fedadamax':0.01,'feddog':0.01}

epsilon_algs = {'fedavgm(exp)': epsilon_fedavgm_exp, 'fedavgm': 0,'fedadam': 0, 'fedprox':0, 'fedprox(exp)':epsilon_fedprox_exp, 'fedavg': 0, 'fedprodigy':0,'feddowg':0.0,'fedadagrad':0, 'fedexp':epsilon_fedexp, 'scaffold': 0, 'scaffold(exp)': epsilon_scaffold_exp,'fednadam': 0,'fedradam' : 0 , 'fedrmsprop' : epsilon_rmsprop,'fedadadelta' : 1e-06,'fedadabound' : 1e-06,'fedamsgrad':0,'fedamsbound':0,'fedadamax':0,'feddog':0}

mu_algs = {'fedavgm(exp)': 0, 'fedavgm': 0, 'fedadam':0, 'fedprox': mu_fedprox, 'fedprox(exp)': mu_fedprox, 'fedavg':0, 'fedadagrad':mu_fedprox, 'fedexp':0, 'fedprodigy':0,'feddowg':0.0,'scaffold':0, 'scaffold(exp)':0,'fednadam':mu_fedprox,'fedradam':mu_fedprox,'fedrmsprop' : 0,'fedadadelta' : 0,'fedadabound' :0,'fedamsgrad':0,'fedamsbound':0,'fedadamax':0,'feddog':0}
alpha_rmsprop = 0.9


n = len(dataset_train)
print ("No. of clients", n)

p = np.zeros((n))

for i in range(n):
  p[i] = len(dataset_train[i])
             
p = p/np.sum(p)

mu_product = 1
v_product = 1 


for alg in algs:


    dict_results[alg] = {}
    
    filename_model_alg = alg + "_" + filename+".pt"

    d = parameters_to_vector(net_glob_org.parameters()).numel()

    sq_grad_acc = torch.zeros(d).to(args['device'])
    net_glob = copy.deepcopy(net_glob_org)
    grad_mom = torch.zeros(d).to(args['device'])
    p0 = torch.zeros(d).to(args['device'])
    p_current = torch.zeros(d).to(args['device'])

    net_glob.train()


    w_glob = net_glob.state_dict()

    loss_t = []

    train_loss_algo_tmp = []
    train_acc_algo_tmp = []
    test_loss_algo_tmp = []
    test_acc_algo_tmp = []
    eta_g_tmp = []
    if(alg == 'feddog'):
        feddog_first_step = True
        feddog_bar = 0.0
        feddog_G = 0.0
        w_init_dog = None
        feddog_reps_rel = 1e-4
        feddog_eps = 1e-2
    
    
    
    # mem_mat = torch.zeros((n, d)).to(args['device'])  ###needed for scaffold
    
    w_vec_estimate = torch.zeros(d).to(args['device'])
    w_avg = torch.zeros(d).to(args['device'])
    delta = torch.zeros(d).to(args['device'])
    v_t = torch.zeros(d).to(args['device'])

    grad_norm_avg_running = 0

    
    
    local_lr = eta_l_algs[alg]
    global_lr = eta_g_algs[alg]
    epsilon = epsilon_algs[alg]
    mu = mu_algs[alg]

    
    for t in range(0,args['rounds']+1):
        

        print ("Algo ", alg, " Round No. " , t)

        local_lr = decay*local_lr
        epsilon = decay*decay*epsilon

        args_hyperparameters = {'mu': mu, 'eta_l':local_lr, 'decay': decay, 'weight_decay': weight_decay, 'eta_g': global_lr, 'use_gradient_clipping': use_gradient_clipping, 'max_norm': max_norm, 'epsilon': epsilon, 'use_augmentation':True}
        
        
        if(dataset=='CIFAR10' or dataset=='CIFAR100' or dataset=='CINIC10'):
          args_hyperparameters['use_augmentation'] = True
        else:
          args_hyperparameters['use_augmentation'] = False
      
        S = args['num_participating_clients']

        ind = np.random.choice(n,S,replace=False)



        grad_avg = torch.zeros(d).to(args['device'])
        u_t = torch.zeros(d).to(args['device'])
        c = torch.zeros((d,)).to(args['device'])
       

        w_init = parameters_to_vector(net_glob.parameters()).to(args['device'])

        grad_norm_sum = 0
        
        p_sum = 0
         
        
        if(alg=='scaffold' or alg=='scaffold(exp)'):
            for i in range(n):
                # c = c+ p[i]*mem_mat[i]
                pass

            

        for i in ind:
            # grad,w_curr = get_grad(copy.deepcopy(net_glob),args, args_hyperparameters, dataset_train[i], alg, i, c)
            grad = get_grad(copy.deepcopy(net_glob),args, args_hyperparameters, dataset_train[i], alg, i, c)
            if isinstance(grad, tuple):
                grad = grad[0]
            grad_norm_sum += p[i]*torch.linalg.norm(grad)**2

            grad_avg = grad_avg + p[i]*grad
            
            p_sum += p[i]
           
            # w_avg += p[i] * w_curr 


        

        with torch.no_grad():



            grad_avg = grad_avg/p_sum
            
            
            grad_norm_avg = grad_norm_sum/p_sum

            eta_g = global_lr

            grad_norm_avg_running = grad_norm_avg +0.9*0.5*grad_norm_avg_running

            
            
            if(alg=='fedavgm' or alg=='fedavgm(ep)'):

              grad_avg = grad_avg + 0.9*grad_mom
                
              grad_mom = grad_avg


            if(alg=='fedadagrad'):
              
              delta = delta + grad_avg**2
                
              grad_avg = grad_avg/(torch.sqrt(delta+epsilon_fedadagrad))
              
              
              
              
              
            
            
            if(alg == 'fedadadelta'):
              rho = 0.9
              # Example of ensuring both are tensors; adjust as necessary based on your context
              u_t_ada = torch.tensor(u_t_ada) if not isinstance(u_t_ada, torch.Tensor) else u_t_ada
              v_t_ada = torch.tensor(v_t_ada) if not isinstance(v_t_ada, torch.Tensor) else v_t_ada

              v_t_ada = v_t_ada*rho + grad_avg*grad_avg*(1-rho)
              delta_x = torch.sqrt(u_t_ada + 1e-03)/torch.sqrt(v_t_ada +epsilon)*grad_avg
              u_t_ada = u_t_ada*rho + delta_x*delta_x*(1-rho)
              
              
            if alg == 'fedprodigy':
                beta1 = 0.9
                beta2 =0.999
                
                epsilon_fedprodigy = 1e-8 
                grad_avg = beta1 * grad_avg + (1 - beta1) * grad_mom
                grad_mom = grad_avg

                delta = beta2 * delta + (1 - beta2) * (grad_mom ** 2)

                numerator = d_coef * torch.sum(grad_avg * (p0 - p_current))
                denominator = torch.sum(torch.abs(grad_avg)) + 1e-12  # avoid div by zero

                d_hat = numerator / denominator
                d_t = min(max(d0, d_hat), d_max)  # safe range

                grad_avg = (grad_avg / (torch.sqrt(delta) + epsilon_fedprodigy)) * d_t
                
                
                
              
              
              
              
              
            
            if(alg=='fedadam'):
              

              grad_avg = 0.1*grad_avg + 0.9*grad_mom
              grad_mom = grad_avg

              delta = 0.01*grad_avg**2 + 0.99*delta

              grad_avg_normalized = grad_avg/(0.1)
              delta_normalized = delta/(0.01)

              grad_avg = (grad_avg_normalized/torch.sqrt(delta_normalized + epsilon_fedadam))
              
              
              
              
            
              
              
            if alg == 'feddowg':
                      if feddowg_first_step:
                             w_init_dowg = w_init.clone()  
                             feddowg_r2 = torch.tensor(dowg_eps, device=w_init.device)
                             feddowg_vt = torch.tensor(0.0, device=w_init.device)
                             feddowg_first_step = False
                      else:
                             dist_squared = torch.norm(w_avg - w_init)
                             feddowg_r2 = torch.max(feddowg_r2, dist_squared)
                             grad_norm_sq = torch.norm(grad_avg)**2
                             feddowg_vt = feddowg_vt + (feddowg_r2**2) * grad_norm_sq

                      
                      denom = torch.sqrt(feddowg_vt) + dowg_eps
                      update_vec = (feddowg_r2 * grad_avg) / denom
                      eta_g = feddowg_r2 / denom
                      
            if(alg == 'fednadam'):
              
              mu_product *= 0.9
              v_product *=0.99
              m_t = 0.9*grad_mom + 0.1*grad_avg
              delta = 0.01*grad_avg**2 + 0.99*delta
              
              grad_mom = m_t
              
              m_t_normalized = ((0.9*m_t) / (1-mu_product) + ((0.1)*grad_avg)/(1-mu_product))
              
              
              delta_normalized = 0.99*delta/(1-v_product)
              
              grad_avg = (m_t_normalized  /torch.sqrt(delta_normalized + epsilon_fedadam))
              
              
              
              
              
              
              
              
              
            if(alg == 'fedradam'):
              new_beta1 *= 0.9
              new_beta2 *= 0.99
              epsilon = 1e-1
              m_t = 0.9*grad_mom + 0.1*grad_avg
              delta = 0.01*grad_avg**2 + 0.99*delta
              
              grad_mom = m_t
    
              mt_hat = m_t / (1-new_beta1)

    
              rho_t = rho_infinity - (2 * t * beta2 / (1 - beta2 + epsilon))
              # print("rho_t " + str(rho_t) )
              # print(rho_t)
              if(rho_t > 5):
                l_t = math.sqrt(1-new_beta2)/torch.sqrt(delta)+epsilon
                r_t = math.sqrt(((rho_t-4)*(rho_t-2)*rho_infinity)/((rho_infinity-4)*(rho_t-2)*rho_t))
                grad_avg = mt_hat*r_t*l_t
              else :
                grad_avg = mt_hat
              grad_avg = mt_hat
            
              
              
              
            
    
              
              
            if(alg == 'fedrmsprop'):
              v_t_rms = alpha_rmsprop*v_t_rms + (1-alpha_rmsprop)*grad_avg*grad_avg
              rms_denom = torch.sqrt(v_t_rms + epsilon_rmsprop)
              grad_avg = grad_avg/rms_denom 
              
              
              
              
            if(alg == 'feddog'):
                
               if feddog_first_step:
                    w_init_dog = w_init.clone()
                    feddog_rbar = feddog_reps_rel * (1.0 + torch.norm(w_init_dog))
                    feddog_G = feddog_eps + (grad_avg.norm()**2)
                    feddog_first_step = False
               else:
                    curr_d = torch.norm(w_init - w_init_dog)
                    feddog_rbar = max(feddog_rbar, curr_d.item())
                    feddog_G += grad_avg.norm().item()**2
                    
               eta_g = feddog_rbar / (torch.sqrt(feddog_G))
              
              
              
              
              
              
              
              
              
            
              
            if(alg == 'fedamsgrad'):
              
              grad_avg = 0.1*grad_avg + 0.9*grad_mom
              grad_mom = grad_avg

              delta = 0.01*grad_avg**2 + 0.99*delta
              v_t = torch.max(v_t, delta)
              grad_avg = (grad_avg/torch.sqrt(v_t + epsilon_fedadam))
            
              
              
              
              
            if(alg == 'fedadamax'):
              
              grad_avg = 0.1*grad_avg + 0.9*grad_mom
              grad_mom = grad_avg
              delta = torch.max(0.99*delta,torch.abs(grad_avg))
              grad_avg_normalized = grad_avg/(0.1)
            

              grad_avg = (grad_avg_normalized/torch.sqrt(delta))
              
              
              
              
              
              
            

            grad_avg_norm = torch.linalg.norm(grad_avg)**2

            if(eta_g == 'adaptive'):

              if(alg!='fedavgm(exp)'):
                eta_g = (0.5*grad_norm_avg/(grad_avg_norm + S*epsilon)).cpu()
              else:
                eta_g = (0.5*grad_norm_avg_running/(grad_avg_norm + S*epsilon)).cpu()
              
              # log_results_to_csv("/home/somya/DeepLearning/fednadam_prox_eta_g_cifar10.csv",t,eta_g.item())
              if(alg!='fedavgm(exp)'):
                eta_g = max(1,eta_g)
                eta_g = 0.9*eta_g
                # log_results_to_csv("/home/somya/DeepLearning/fedadam_eta_g_cifar10.csv",t,eta_g.item())

            eta_g_tmp.append(eta_g)

            w_vec_prev = w_vec_estimate
           
            w_vec_estimate =  parameters_to_vector(net_glob.parameters()) + eta_g*grad_avg
            

            if(t>0):
              w_vec_avg = (w_vec_estimate+w_vec_prev)/2
            else:
              w_vec_avg = w_vec_estimate


            vector_to_parameters(w_vec_estimate,net_glob.parameters())
        
        
        
        net_eval = copy.deepcopy(net_glob)

        if(alg=='fedexp' or alg=='scaffold(exp)' or alg=='fedprox(exp)' or alg=='fedavgm(exp)'):
          vector_to_parameters(w_vec_avg, net_eval.parameters())

        sum_loss_train = 0
        sum_acc_train = 0
        for i in range(n):
                test_acc_i, test_loss_i = test_img(net_eval, dataset_train[i],args)

                sum_loss_train += test_loss_i
                sum_acc_train += test_acc_i

        sum_loss_train = sum_loss_train/n
        sum_acc_train = sum_acc_train/n



        print ("Training Loss ", sum_loss_train, "Training Accuracy ", sum_acc_train)
        log_results_to_csv("/home/somya/experiments/fedexp_loss_shakespeare.csv",t,sum_loss_train)
        # log_results_to_csv("/home/somya/DeepLearning/fedexp_dowg_train_accuracy_cifar10.csv",t,sum_acc_train)
        sum_loss_test = 0
        sum_acc_test = 0
        test_acc_i, test_loss_i = test_img(net_eval, dataset_test_global,args)
        sum_loss_test = test_loss_i
        sum_acc_test = test_acc_i


        print ("Test Loss", sum_loss_test, "Test Accuracy ", sum_acc_test)
        log_results_to_csv("/home/somya/experiments/fedexp_test_shakespeare.csv",t,sum_acc_test)
        # log_results_to_csv("/home/somya/DeepLearning/fedexp_dowg_test_loss_cifar10.csv",t,sum_loss_test)
        
              # train_loss_algo_tmp.append(sum_loss_train)
              # train_acc_algo_tmp.append(sum_acc_train)
        # if(t%print_every_test==0):


        #   if(t%print_every_train==0):
              
        #       sum_loss_train = 0
        #       sum_acc_train = 0
        #       for i in range(n):
        #         test_acc_i, test_loss_i = test_img(net_eval, dataset_train[i],args)

        #         sum_loss_train += test_loss_i
        #         sum_acc_train += test_acc_i

        #       sum_loss_train = sum_loss_train/n
        #       sum_acc_train = sum_acc_train/n



        #       print ("Training Loss ", sum_loss_train, "Training Accuracy ", sum_acc_train)
        
        #       train_loss_algo_tmp.append(sum_loss_train)
        #       train_acc_algo_tmp.append(sum_acc_train)


          
        #   sum_loss_test = 0
        #   sum_acc_test = 0

          
        #   test_acc_i, test_loss_i = test_img(net_eval, dataset_test_global,args)
        #   sum_loss_test = test_loss_i
        #   sum_acc_test = test_acc_i


        #   print ("Test Loss", sum_loss_test, "Test Accuracy ", sum_acc_test)

          

        #   test_loss_algo_tmp.append(sum_loss_test)
        #   test_acc_algo_tmp.append(sum_acc_test)

        #   dict_results[alg][alg+"_training_loss"] = train_loss_algo_tmp
        #   dict_results[alg][alg+"_training_accuracy"] = train_acc_algo_tmp
        #   dict_results[alg][alg+"_test_loss"] = test_loss_algo_tmp
        #   dict_results[alg][alg+"_testing_accuracy"] = test_acc_algo_tmp
        #   dict_results[alg][alg+"_global_learning_rate"] = eta_g_tmp


        #   torch.save(net_glob, filename_model_alg)


        #   with open(filename_txt, 'w') as f:    
        #     for i in dict_results.keys():
        #       for key, value in dict_results[i].items():
        #         f.write(key+" ")
        #         f.write(str(value))
        #         f.write("\n")





