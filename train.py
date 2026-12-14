import argparse
from pathlib import Path
import copy
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import CNN

ROOT = Path(__file__).resolve().parent
MEAN = (0.4914,0.4822,0.4465)
STD = (0.247,0.243,0.261)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 10: parser.error('At least 10 epochs are required')
    torch.manual_seed(42)
    out = ROOT / 'outputs'; out.mkdir(exist_ok=True)
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
    aug = transforms.Compose([transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip(), transforms.RandomRotation(12), transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
    train = datasets.CIFAR10(ROOT/'data',train=True,download=True,transform=aug)
    val = datasets.CIFAR10(ROOT/'data',train=True,download=False,transform=plain)
    test = datasets.CIFAR10(ROOT/'data',train=False,download=True,transform=plain)
    indices = torch.randperm(len(train)).tolist()
    loaders = [DataLoader(ds,batch_size=args.batch_size,shuffle=(i==0),num_workers=0) for i,ds in enumerate([Subset(train,indices[5000:]),Subset(val,indices[:5000]),test])]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,flush=True)
    model = CNN().to(device); loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.0001)
    def run(loader, training=False):
        model.train(training); total=correct=0; loss_sum=0.; actual=[]; predicted=[]
        with torch.set_grad_enabled(training):
            for x,y in loader:
                x,y=x.to(device),y.to(device)
                if training: optimizer.zero_grad()
                logits=model(x); loss=loss_fn(logits,y)
                if training: loss.backward(); optimizer.step()
                p=logits.argmax(1); total+=len(y); correct+=(p==y).sum().item(); loss_sum+=loss.item()*len(y)
                if not training: actual.extend(y.cpu().tolist()); predicted.extend(p.cpu().tolist())
        return loss_sum/total,correct/total,actual,predicted
    best=float('inf'); stale=0; history=[]; best_state=None
    for epoch in range(1,args.epochs+1):
        tl,ta,_,_=run(loaders[0],True); vl,va,_,_=run(loaders[1]); history.append((tl,vl,ta,va))
        print(f'Epoch {epoch}/{args.epochs} | train loss {tl:.4f} | val loss {vl:.4f} | val accuracy {va:.2%}',flush=True)
        if vl < best:
            best=vl; stale=0; best_state=copy.deepcopy(model.state_dict())
        else: stale+=1
        if epoch>=10 and stale>=5:
            print('Early stopping'); break
    model.load_state_dict(best_state); torch.save(model.state_dict(),out/'cnn_model.pt')
    _,acc,y,p=run(loaders[2]); report=classification_report(y,p,labels=list(range(10)),target_names=test.classes,zero_division=0)
    result=f'Test accuracy: {acc:.2%}\n\n{report}'; print(result); (out/'classification_report.txt').write_text(result)
    ConfusionMatrixDisplay.from_predictions(y,p,labels=list(range(10)),display_labels=test.classes,xticks_rotation=45,cmap='Blues'); plt.tight_layout(); plt.savefig(out/'confusion_matrix.png',dpi=160); plt.close()
    for name,cols in [('loss',(0,1)),('accuracy',(2,3))]:
        plt.figure(); plt.plot(range(1,len(history)+1),[h[cols[0]] for h in history],label='Training'); plt.plot(range(1,len(history)+1),[h[cols[1]] for h in history],label='Validation'); plt.xlabel('Epoch'); plt.ylabel(name); plt.legend(); plt.tight_layout(); plt.savefig(out/f'{name}.png',dpi=160); plt.close()

if __name__=='__main__': main()
