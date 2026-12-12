using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.ApplicationModel;
using Windows.Devices.Bluetooth.Le;
using Windows.Foundation;
using Windows.UI;
using System;
using System.Threading.Tasks;
using System.Threading.CancellationToken;

namespace SmallWinUI;

public sealed partial class MainPage : Page
{
    private Guid? _deviceGuid;
    private BleAdvertiser? _advertiser;
    private BleScanner? _scanner;
    private uint _signalCounter = 0;
    private DateTimeOffset? _lastSentTime;
    private DateTimeOffset? _lastReceivedTime;
    private CancellationTokenSource? _cts;
    private bool _isAdvertising;

    public MainPage()
    {
        InitializeComponent();
        SetupBluetooth();
    }

    private async void ConnectButton_Click(object sender, RoutedEventArgs e)
    {
        ConnectButton.IsEnabled = false;
        SendButton.IsEnabled = false;

        try
        {
            // Scan for BLE devices
            await ScanForDevicesAsync();
        }
        catch (Exception ex)
        {
            StatusTextBlock2.Text += $"\nError scanning: {ex.Message}";
        }
    }

    private async Task ScanForDevicesAsync()
    {
        // Start scanning
        await _scanner?.StartAsync();
        
        // Wait a moment for devices to appear
        await Task.Delay(3000);
        
        // Stop scanning to avoid duplicate callbacks
        await _scanner?.StopAsync();
        
        // Look for devices in the results
        foreach (var device in _scanner?.Devices)
        {
            if (device.DeviceGuid != Guid.Empty)
            {
                _deviceGuid = device.DeviceGuid;
                break;
            }
        }

        if (_deviceGuid.HasValue)
        {
            StatusTextBlock2.Text += $"\nFound device: {device.Name ?? "Unknown"}";
            ConnectButton.IsEnabled = false;
            SendButton.IsEnabled = true;
        }
        else
        {
            StatusTextBlock2.Text += "\nNo BLE device found.";
        }
    }

    private async void SendButton_Click(object sender, RoutedEventArgs e)
    {
        if (_deviceGuid == null) return;

        // Start advertising if not already
        if (_advertiser == null)
        {
            _advertiser = BleAdvertiser.Create();
            await _advertiser.StartAsync();
            _isAdvertising = true;
        }

        // Send a signal
        _signalCounter++;
        _lastSentTime = DateTimeOffset.Now;
        
        // Create a simple advertisement
        var advInfo = new AdvertisementInfo
        {
            AdvertisementType = AdvertisementType.Custom,
            ManufacturerData = new byte[1] { (byte)(_signalCounter % 256) },
            ServiceUuids = new[] { Guid.Empty }
        };

        try
        {
            await _advertiser.AdvertiseAsync(advInfo);
            StatusTextBlock2.Text += $"\nSent signal #{_signalCounter} at {DateTimeOffset.Now:HH:mm:ss.fff}";
        }
        catch (Exception ex)
        {
            StatusTextBlock2.Text += $"\nError advertising: {ex.Message}";
        }
    }

    private async void SetupBluetooth()
    {
        try
        {
            // Create scanner
            _scanner = BleScanner.Create();
            await _scanner.StartAsync();
            
            // Wait for devices
            await Task.Delay(5000);
            
            // Stop scanning to avoid duplicate callbacks
            await _scanner.StopAsync();
        }
        catch (Exception ex)
        {
            StatusTextBlock2.Text += $"\nBluetooth setup error: {ex.Message}";
        }
    }
}
