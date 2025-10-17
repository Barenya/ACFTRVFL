  %%%%%%%%%%%%%%%%%THIS IS THE MAIN CODE FOR ACFTRVFL%%%%%%%%%%%%%%%%%%%
  %%%AUTHORS USING THIS CODE MUST REFER TO%%%%%%%%%%%%%%%%%%%%%%
  %
  %Hazarika, B. B., Gupta, D., & Borah, P. (2023). Fuzzy twin support vector machine based on affinity and class probability for class imbalance learning. Knowledge and Information Systems, 65(12), 5259-5288.
  %Hazarika, B. B., & Gupta, D. (2023). Affinity based fuzzy kernel ridge regression classifier for binary class imbalance learning. Engineering Applications of Artificial Intelligence, 117, 105544.
  
function [results, time]=RVFL_train_val(train, test, type,IR,L, c, mu,alph, w_vec, b_vec)
trainX = train(:, 1:end-1);
trainY = train(:, end);
testX = test(:, 1:end-1);
testY = test(:, end);
mv = affinity_probability(trainX, trainY, IR, alph, 'rbf', mu);
%%%%AFFINITY AND CLASS PROBABILITY BASED MEMBERSHIP%%%%

S = diag(mv);

link=true;
mode=1;
Scale=1;
Scalemode=1;

U_trainY = unique(trainY);
nclass = numel(U_trainY);
trainY_temp = zeros(numel(trainY),nclass);
% 0-1 coding for the target 

for i=1:nclass
    idx = trainY == U_trainY(i);
    
    trainY_temp(idx,i) = 1;
end

[Nsample,Nfea] = size(trainX);
N = L;
Weight = w_vec;
Bias = b_vec';

tic

Bias_train = repmat(Bias,Nsample,1);
H = trainX*Weight + Bias_train;

switch lower(type)
    case {'sig','sigmoid'}
      
        if Scale
          
            Saturating_threshold=[-4.6,4.6];
            Saturating_threshold_activate=[0,1];
            if Scalemode==1;
         
           [H,k,b]=Scale_feature(H,Saturating_threshold,Scale);
            elseif Scalemode==2
                
           [H,k,b]=Scale_feature_separately(H,Saturating_threshold,Scale);
            end
			else 
% 		k=1;
% 		b=0;
        end
        H = 1 ./ (1 + exp(-H));
    case {'sin','sine'}
       
         
        if Scale
   
           Saturating_threshold=[-pi/2,pi/2];
           Saturating_threshold_activate=[-1,1];
           if Scalemode==1
               
            [H,k,b]=Scale_feature(H,Saturating_threshold,Scale);
          elseif Scalemode==2
            [H,k,b]=Scale_feature_separately(H,Saturating_threshold,Scale);
           end
        end
        H = sin(H);    
    case {'hardlim'}
        
        H = double(hardlim(H));
    case {'tribas'}
       
         if Scale
          
            Saturating_threshold=[-1,1];
            Saturating_threshold_activate=[0,1];
            if Scalemode==1
         
            [H,k,b]=Scale_feature(H,Saturating_threshold,Scale);
            elseif Scalemode==2
         
             [H,k,b]=Scale_feature_separately(H,Saturating_threshold,Scale);
            end
        end
        H = tribas(H);
    case {'radbas'}
       
        if Scale
           
            Saturating_threshold=[-2.1,2.1];
            Saturating_threshold_activate=[0,1];
            if Scalemode==1
          
            [H,k,b]=Scale_feature(H,Saturating_threshold,Scale);
           elseif Scalemode==2
          
            [H,k,b]=Scale_feature_separately(H,Saturating_threshold,Scale);
            end
        end
        H = radbas(H);
           
    case {'sign'}
        H = sign(H);
    
    case {'multi','multiquadratic'}
        
        no_input = size(trainX,1);
        no_hidden = size(w_vec,2);
        H = zeros(no_input,no_hidden);
        
        for i=1:no_input
            for j=1:no_hidden
                H(i,j) = sqrt(norm(trainX(i,:)'-w_vec(:,j))^2+b_vec(j)^2); % multiquard
            end
        end
      
        if Scale
            Saturating_threshold = [0, 1];
            Saturating_threshold_activate = [0, 1];
            
            if Scalemode == 1
                [H,k,b] = Scale_feature(H, Saturating_threshold, Scale);
            elseif Scalemode == 2
                [H,k,b] = Scale_feature_separately(H,Saturating_threshold, Scale);
            end
        else
%             k = 1;
%             b = 0;
        end
end

if link
    
    switch Scalemode
        case 1
            trainX_temp = trainX.*k+b;
            H = [H, trainX_temp];
        case 2
            [trainX_temp,ktr,btr] = Scale_feature_separately(trainX, Saturating_threshold_activate, Scale);
            H = [H, trainX_temp];
        otherwise
            H=[H, trainX];
    end
end

H(isnan(H))=0;

if mode==2
    beta = pinv(H)*trainY_temp;

elseif mode==1
        
    C = c;
    
    if N<Nsample
		beta = H'*(( ( H * H' )+( S/C )) \ trainY_temp);

       
    else
        beta=H'*((eye(size(H,1))/C+H* H') \ trainY_temp);
       
    end
else
        error('Unsupport mode, only Regularized least square and Moore-Penrose pseudoinverse are allowed. ');
end

time = toc;

Bias_test = repmat(Bias, numel(testY), 1);
H_test = testX*Weight + Bias_test;

switch lower(type)
    case {'sig','sigmoid'}
        if Scale
            H_test=H_test.*k+b;
        elseif Scalemode==2
            nSamtest=size(H_test,1);
            kt=repmat(k,nSamtest,1);
            bt=repmat(b,nSamtest,1);
            H_test=H_test.*kt+bt;
        end
        H_test = 1 ./ (1 + exp(-H_test));
        
    case {'sin','sine'}
       
       if Scale
           if Scalemode==1
            H_test=H_test.*k+b;
           elseif Scalemode==2
            nSamtest=size(H_test,1); 
            kt=repmat(k,nSamtest,1);
            bt=repmat(b,nSamtest,1);
            H_test=H_test.*kt+bt;
           end
        end
        H_test = sin(H_test);    
    case {'hardlim'}
       
        H_test = double(hardlim(H_test));
    case {'tribas'}
       
          if Scale
              if Scalemode==1
            H_test=H_test.*k+b;
             elseif Scalemode==2
            nSamtest=size(H_test,1); 
            kt=repmat(k,nSamtest,1);
            bt=repmat(b,nSamtest,1);
            H_test=H_test.*kt+bt;
              end
         end
        H_test = tribas(H_test);
    case {'radbas'}
       
       
          if Scale
              if Scalemode==1
                H_test=H_test.*k+b;
              elseif Scalemode==2
              nSamtest=size(H_test,1); 
              kt=repmat(k,nSamtest,1);
              bt=repmat(b,nSamtest,1);
              H_test=H_test.*kt+bt;
              end
         end
        H_test = radbas(H_test);
     case {'sign'}
         
        H_test = sign(H_test);
    
    case {'multi','multiquadratic'}
        
        no_input = size(testX,1);
        no_hidden = size(w_vec,2);
        H_test = zeros(no_input,no_hidden);
        
        for i=1:no_input
            for j=1:no_hidden
                H_test(i,j) = sqrt(norm(testX(i,:)'-w_vec(:,j))^2 + b_vec(j)^2); % multiquard
            end
        end
      
        if Scale
            Saturating_threshold = [0, 1];
            Saturating_threshold_activate = [0, 1];
            
            if Scalemode == 1
                [H_test, k, b] = Scale_feature(H_test, Saturating_threshold, Scale);
            elseif Scalemode == 2
                [H_test, k, b] = Scale_feature_separately(H_test, Saturating_threshold, Scale);
            end
        else
            k = 1;
            b = 0;
        end
                        
end
 

if link
    switch Scalemode
        case 1
            testX_temp = testX.*k + b;
            H_test=[H_test, testX_temp];
        case 2
            nSamtest=size(H_test,1); 
            kt=repmat(ktr,nSamtest,1);
            bt=repmat(btr,nSamtest,1);
            testX_temp=testX.*kt+bt;   
            H_test=[H_test,testX_temp]; 
        otherwise
            H_test=[H_test, testX];
    end
end

H_test(isnan(H_test))=0;
testY_temp = H_test * beta;
Yt_temp = zeros(numel(testY), 1);

for i=1:numel(testY)
    [maxvalue,idx] = max( testY_temp(i, :) );
    Yt_temp(i) = U_trainY( idx );
end
accuracy = length( find( Yt_temp==testY ) ) / numel(testY) * 100;

[results]=resultsall(testY,Yt_temp);
results = results';
end
function [Output,k,b]=Scale_feature(Input,Saturating_threshold,ratio)
Min_value=min(min(Input));
Max_value=max(max(Input));
min_value=Saturating_threshold(1)*ratio;
max_value=Saturating_threshold(2)*ratio;
k=(max_value-min_value)/(Max_value-Min_value);
b=(min_value*Max_value-Min_value*max_value)/(Max_value-Min_value);
Output=Input.*k+b;
end
function [Output,k,b]=Scale_feature_separately(Input,Saturating_threshold,ratio)
nNeurons=size(Input,2);
k=zeros(1,nNeurons);
b=zeros(1,nNeurons);
Output=zeros(size(Input));
min_value=Saturating_threshold(1)*ratio;
max_value=Saturating_threshold(2)*ratio;
for i=1:nNeurons
Min_value=min(Input(:,i));
Max_value=max(Input(:,i));
k(i)=(max_value-min_value)/(Max_value-Min_value);
b(i)=(min_value*Max_value-Min_value*max_value)/(Max_value-Min_value);
Output(:,i)=Input(:,i).*k(i)+b(i);
end
end
    
    
    
    
    
    
    
    
